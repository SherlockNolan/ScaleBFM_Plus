"""Runner for SuperMimic-style training (world model + BPTT) of the humanoid transformer policy.

Training alternates vectorised simulator steps (collected into the replay buffer) with updates of the world model,
actor and critic at a fixed update-to-data ratio. Checkpoints keep the format of :class:`OnPolicyRunner`, so the
existing play / export scripts load them unchanged; the SuperMimic state is stored under an extra key.
"""

from __future__ import annotations

import inspect
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

import my_rsl_rl
from my_rsl_rl.algorithms.supermimic import SuperMimic
from my_rsl_rl.modules import ActorCriticHumanoidTransformer
from my_rsl_rl.runners.on_policy_runner import OnPolicyRunner
from my_rsl_rl.runners.supermimic_logging import UPDATE_TAGS, CollectionStatistics, write_scalars
from my_rsl_rl.runners.training_budget import TrainingBudget, cosine_lr_ratio
from my_rsl_rl.utils import resolve_obs_groups, store_code_state
from my_rsl_rl.utils.compile_cache import CompileCache, source_digest


class SuperMimicRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        self.cfg = train_cfg
        self.sm_cfg = dict(train_cfg["supermimic"])
        self.policy_cfg = train_cfg["policy"]
        self.alg_cfg = train_cfg.get("algorithm", {})
        self.device = device
        self.env = env
        self._configure_multi_gpu()
        self.command_name = self.cfg.get("command_name", "motion")
        self.save_interval = self.cfg["save_interval"]
        self.eval_metric_keys = self.cfg.get("eval_metric_keys", [])
        self.eval_max_steps = self.cfg.get("eval_max_steps", None)
        self.success_metric_dict = self.cfg.get("success_metric_dict", {})

        self.task = env.unwrapped.make_imagination_task()
        obs = self.env.get_observations()
        # The critic of the PPO policy is not trained here but kept so that checkpoints load into PPO runners.
        for name, shape in self.sm_cfg.pop("ppo_critic_obs_shapes").items():
            obs[name] = torch.zeros(obs.batch_size[0], *shape, device=obs.device)
        self.cfg["obs_groups"] = resolve_obs_groups(obs, self.cfg["obs_groups"], ["critic"])
        policy_cfg = dict(self.policy_cfg)
        policy_cfg.pop("class_name")
        self.policy = ActorCriticHumanoidTransformer(
            obs, self.cfg["obs_groups"], self.env.num_actions, **policy_cfg
        ).to(device)
        for m in self.policy.modules():
            if hasattr(m, "need_weights"):
                m.need_weights = False
        self.utd = self.sm_cfg.pop("update_to_data_ratio")
        self.warmup_env_steps = self.sm_cfg.pop("warmup_env_steps")
        self.wm_only_updates = self.sm_cfg.pop("wm_only_updates")
        self.lr_final_ratio = self.sm_cfg.pop("lr_final_ratio")
        self.lr_decay_fraction = self.sm_cfg.pop("lr_decay_fraction", 1.0)
        self.max_train_hours = self.sm_cfg.pop("max_train_hours")
        self.budget_mode = self.sm_cfg.pop("budget_mode", "hours")
        self.eval_interval_updates = self.sm_cfg.pop("eval_interval_updates", 0)
        self.eval_interval_minutes = self.sm_cfg.pop("eval_interval_minutes")
        self.log_interval = self.sm_cfg.pop("log_interval")
        if self.log_interval < 1 or self.eval_interval_updates < 0:
            raise ValueError("log_interval must be positive and eval_interval_updates nonnegative")
        if self.eval_interval_updates and self.eval_interval_updates % self.log_interval:
            raise ValueError("eval_interval_updates must be a multiple of log_interval")
        self.alg = SuperMimic(self.policy, self.task, self.env.num_envs, device, self.env.num_actions, **self.sm_cfg)
        alg = self.alg
        self.compile_cache = CompileCache(
            os.environ.get("SCALETRACK_COMPILE_CACHE_DIR"),
            dict(
                source=source_digest(Path(__file__).resolve().parents[1], Path(inspect.getfile(type(self.task))).parent),
                policy=policy_cfg,
                shapes=(alg.imagination_batch_size, alg.actor_micro_batch_size, alg.horizon, alg.wm_batch_size,
                        alg.wm_window, alg.history_length, alg.actor_checkpointing),
            ),
        )  # fmt: skip

        self.disable_logs = self.is_distributed and self.gpu_global_rank != 0
        self.log_dir = log_dir
        self.managed_run_layout = train_cfg.get("managed_run_layout", False)
        self.checkpoint_dir = None if log_dir is None else Path(log_dir)
        self.metrics_dir = None
        if self.managed_run_layout and self.checkpoint_dir is not None:
            self.checkpoint_dir = Path(log_dir) / "checkpoints"
            self.metrics_dir = Path(log_dir) / "metrics"
        self.writer = None
        self.num_updates = 0
        self.env_steps = 0
        self.current_learning_iteration = 0
        self.git_status_repos = [my_rsl_rl.__file__]
        if not self.disable_logs:
            actor_params = sum(p.numel() for p in self.policy.actor.parameters())
            actor_params += sum(p.numel() for p in self.policy.actor_task_embedder.parameters())
            print(
                f"[model] deployment_actor_parameters={actor_params} world_size={self.gpu_world_size} "
                f"imagination_global_batch={self.alg.imagination_batch_size * self.gpu_world_size} "
                f"learning_rates={self.alg.base_lrs}",
                flush=True,
            )

    # ------------------------------------------------------------------ distributed helpers

    def _broadcast_values(self, *values: float) -> list[float]:
        """Rank 0's values on every rank (decisions taken from rank 0's wall clock)."""
        if not self.is_distributed:
            return list(values)
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        dist.broadcast(t, src=0)
        return t.tolist()

    def _broadcast_scalar(self, x: float) -> float:
        return self._broadcast_values(x)[0]

    def _allreduce_sum(self, t: torch.Tensor) -> torch.Tensor:
        if self.is_distributed:
            dist.all_reduce(t)
        return t

    def _prepare_logging_writer(self) -> None:
        if self.log_dir is None or self.writer is not None or self.disable_logs:
            return
        if not self.managed_run_layout or self.cfg.get("logger", "tensorboard").lower() != "tensorboard":
            super()._prepare_logging_writer()
        else:
            from torch.utils.tensorboard import SummaryWriter

            self.logger_type = "tensorboard"
            self.writer = SummaryWriter(log_dir=str(Path(self.log_dir) / "tensorboard"), flush_secs=10)
        if self.metrics_dir is not None:
            self.metrics_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ training

    def learn(self, num_learning_iterations: int = 0, init_at_random_ep_len: bool = False) -> None:
        """Train for ``max_train_hours`` of wall-clock time (or ``num_learning_iterations`` updates if > 0)."""
        self._prepare_logging_writer()
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        if self.log_dir is not None and not self.disable_logs and not self.managed_run_layout:
            store_code_state(self.log_dir, self.git_status_repos)
        task, alg, buf = self.task, self.alg, self.alg.buffer
        max_updates = num_learning_iterations if num_learning_iterations > 0 else None
        self.budget = TrainingBudget(self.budget_mode, max_updates, self.max_train_hours)
        budget_s = self.budget.seconds
        t_start = time.time()
        replay_start_step = self.env_steps
        last_eval = t_start
        policy_start = None  # wall-clock time of the first policy update (hour budgets schedule the LR over time)
        lr_ratio = 1.0
        command = self.env.unwrapped.command_manager.get_term(self.command_name)
        if not self.disable_logs:
            print(
                f"[budget] mode={self.budget_mode} target_updates={max_updates} hours={self.max_train_hours} "
                f"eval_interval_updates={self.eval_interval_updates}",
                flush=True,
            )
        if self.budget.reached(self.num_updates, 0.0):
            self._checkpoint_and_eval(final=True)
            return
        if self.compile_cache.load() and not self.disable_logs:
            print(f"[compile] loaded cached artifacts {self.compile_cache.path}", flush=True)
        utd_acc = 0.0
        timers = {"sim": 0.0, "wm": 0.0, "policy": 0.0}
        update_sums: dict[str, float] = {}
        update_counts: dict[str, int] = {}
        window_updates = 0
        window_start = time.perf_counter()
        collection = None if self.log_dir is None else CollectionStatistics(
            self.env.unwrapped, task.max_step_reward, self.device
        )

        obs = self.env.get_observations().to(self.device)
        state, info = task.read_state(), task.step_info()
        ep_start = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)
        stop = False
        while not stop:
            if hasattr(command, "set_failure_reset_active"):
                command.set_failure_reset_active(
                    not command.cfg.failure_reset.activate_after_world_model_warmup
                    or (self.num_updates >= self.wm_only_updates and self.env_steps >= self.warmup_env_steps)
                )
            # ---- collect one vectorised step
            t0 = time.perf_counter()
            actions = alg.act(obs)
            obs, rewards, dones, _ = self.env.step(actions)
            obs = obs.to(self.device)
            executed_actions = task.executed_actions()
            buf.add(state, actions, executed_actions, info, ep_start)
            reset_ids = dones.nonzero().squeeze(-1)
            buf.add_terminal(reset_ids, task.terminal_state(reset_ids))
            state, info, ep_start = task.read_state(), task.step_info(), dones.bool()
            if collection is not None:
                collection.record_step(rewards, executed_actions, reset_ids)
            self.env_steps += 1
            timers["sim"] += time.perf_counter() - t0
            # Checkpoints store optimizer state but not replay rows.
            if self.env_steps - replay_start_step < self.warmup_env_steps:
                continue

            # ---- updates at the configured update-to-data ratio
            utd_acc += self.utd
            while utd_acc >= 1.0:
                utd_acc -= 1.0
                if self.num_updates == self.wm_only_updates:
                    policy_start = time.time() - t_start
                if self.budget_mode == "updates":
                    lr_ratio = self._lr_ratio(self.budget.policy_progress(self.num_updates, self.wm_only_updates, 0.0, None))
                alg.set_lr_ratio(lr_ratio)
                buf.prepare(alg.wm_window, alg.history_length)
                t0 = time.perf_counter()
                m = alg.update_world_model()
                torch.cuda.synchronize()
                timers["wm"] += time.perf_counter() - t0
                m["wm_learning_rate"] = alg.wm_optimizer.param_groups[0]["lr"]
                if self.num_updates >= self.wm_only_updates:
                    t0 = time.perf_counter()
                    m.update(alg.update_policy())
                    torch.cuda.synchronize()
                    timers["policy"] += time.perf_counter() - t0
                    m["policy_loss"] = -m.pop("imag_objective") / alg.horizon
                    m["actor_learning_rate"] = alg.actor_optimizer.param_groups[0]["lr"]
                    m["critic_learning_rate"] = alg.critic_optimizer.param_groups[0]["lr"]
                for k, v in m.items():
                    update_sums[k] = update_sums.get(k, 0.0) + v
                    update_counts[k] = update_counts.get(k, 0) + 1
                window_updates += 1
                self.num_updates += 1
                self.current_learning_iteration = self.num_updates
                if self.num_updates == self.wm_only_updates + 1 and self.compile_cache.save() and not self.disable_logs:
                    print(f"[compile] saved artifacts {self.compile_cache.path}", flush=True)
                stop = self.budget_mode == "updates" and self.budget.reached(self.num_updates, 0.0)

                if self.num_updates % self.log_interval == 0 or stop:
                    elapsed = time.time() - t_start
                    if self.is_distributed:
                        policy_updates = update_counts.get("policy_loss", 0)
                        for key, value in alg.drain_communication_ms().items():
                            count = window_updates if key == "allreduce_ms/wm" else policy_updates
                            if count:
                                update_sums[key] = value
                                update_counts[key] = count
                    self._log(
                        update_sums, update_counts, window_updates, timers, collection,
                        elapsed, time.perf_counter() - window_start,
                    )
                    update_sums, update_counts, window_updates = {}, {}, 0
                    timers = {k: 0.0 for k in timers}
                    if self.budget_mode == "hours":
                        out_of_time, eval_due, progress = self._broadcast_values(
                            float(elapsed > budget_s),
                            float((time.time() - last_eval) / 60.0 > self.eval_interval_minutes),
                            self.budget.policy_progress(self.num_updates, self.wm_only_updates, elapsed, policy_start),
                        )
                        lr_ratio = self._lr_ratio(progress)
                        stop = bool(out_of_time) or self.budget.reached(self.num_updates, 0.0)
                        evaluate = bool(eval_due)
                    else:
                        evaluate = bool(
                            self.eval_interval_updates and self.num_updates % self.eval_interval_updates == 0
                        )
                    if evaluate and not stop:
                        self._checkpoint_and_eval()
                        last_eval = time.time()
                        obs = self.env.get_observations().to(self.device)
                        state, info = task.read_state(), task.step_info()
                        ep_start[:] = True
                        if collection is not None:
                            collection.reset_partial_episodes()
                    window_start = time.perf_counter()
                if stop:
                    break
        self._checkpoint_and_eval(final=True)

    def _lr_ratio(self, progress: float) -> float:
        return cosine_lr_ratio(progress, self.lr_final_ratio, self.lr_decay_fraction)

    def _checkpoint_and_eval(self, final: bool = False) -> None:
        if self.checkpoint_dir is not None and not self.disable_logs:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.save(str(self.checkpoint_dir / f"model_{self.num_updates}.pt"))
        eval_dict = self.evaluate_test_set()
        if self.writer is not None and not self.disable_logs:
            metrics_path = self.metrics_dir / "eval.jsonl" if self.metrics_dir is not None else None
            write_scalars(
                self.writer, metrics_path, self.num_updates, {f"Metrics/Task/eval/{k}": v for k, v in eval_dict.items()}
            )
            if eval_dict:
                print("[eval] " + " ".join(f"{k}={v:.4f}" for k, v in eval_dict.items()), flush=True)
            self.writer.flush()
        if not final:
            self.env.reset()
            self.alg.buffer.end_all_episodes()
            self.env.unwrapped.command_manager.get_term(self.command_name).ep_len.zero_()

    def _log(
        self, update_sums, update_counts, window_updates, timers, collection, elapsed, window_seconds
    ) -> None:
        if collection is None:
            return
        scalars, step_count = collection.drain(self._allreduce_sum)
        names = tuple(update_sums)
        stats = torch.tensor(
            [[update_sums[key], update_counts[key]] for key in names], dtype=torch.float64, device=self.device
        )
        self._allreduce_sum(stats)
        command = self.env.unwrapped.command_manager.get_term(self.command_name)
        reset_stats = command.drain_reset_statistics() if hasattr(command, "drain_reset_statistics") else None
        if reset_stats is not None:
            group_names, values = reset_stats
            values = self._allreduce_sum(values)
        if self.disable_logs or self.writer is None:
            return
        update_means = {key: total / count for key, (total, count) in zip(names, stats.tolist())}
        for key, value in update_means.items():
            if key in UPDATE_TAGS:
                scalars[UPDATE_TAGS[key]] = value
            elif key.startswith("imag_reward/"):
                term = key.split("/", 1)[1]
                scalars[f"Reward/imagined_step/{term}_mean"] = value
        if reset_stats is not None:
            stat_names = command.reset_sampler.STAT_NAMES
            count = dict(zip(stat_names, values[: len(stat_names)].tolist()))
            total = count["total"]
            prefix = "Metrics/Env/reset"
            for key in ("total", "failed", "eligible", "local", "global", "timeout", "early_failure", "retry_limit"):
                scalars[f"{prefix}/{key}_count"] = count[key]
            if total:
                scalars[f"{prefix}/local_fraction"] = count["local"] / total
                for name, n in zip(group_names, values[len(stat_names) :].tolist()):
                    scalars[f"Metrics/Env/sampling/{name}_share"] = n / total
            if count["eligible"]:
                scalars[f"{prefix}/eligible_local_fraction"] = count["local"] / count["eligible"]
            for source in ("local", "global"):
                if count[source]:
                    scalars[f"{prefix}/{source}_episode_steps_mean"] = count[f"{source}_episode_steps"] / count[source]
            print(
                f"[reset] update={self.num_updates} local={count['local']:.0f}/{total:.0f} "
                f"eligible={count['eligible']:.0f} retry_limit={count['retry_limit']:.0f}",
                flush=True,
            )
        scalars.update({
            "Perf/collection_time": timers["sim"] / window_updates,
            "Perf/learning_time": (timers["wm"] + timers["policy"]) / window_updates,
            "Perf/world_model_time": timers["wm"] / window_updates,
            "Perf/policy_time": timers["policy"] / window_updates,
            "Perf/iteration_time": window_seconds / window_updates,
            "Perf/total_fps": step_count / window_seconds,
            "Perf/elapsed_hours": elapsed / 3600.0,
            "Perf/vector_env_steps": self.env_steps,
        })
        metrics_path = self.metrics_dir / "train.jsonl" if self.metrics_dir is not None else None
        write_scalars(self.writer, metrics_path, self.num_updates, scalars)

        def display(tag: str, fmt: str) -> str:
            return format(scalars[tag], fmt) if tag in scalars else "--"

        print(
            f"update {self.num_updates} | {elapsed / 3600:.2f} h | vector steps {self.env_steps} | "
            f"reward {display('Train/mean_reward', '.3f')} length {display('Train/mean_episode_length', '.1f')} | "
            f"wm nse {display('Loss/world_model_nse_1step', '.4f')}/{display('Loss/world_model_nse_kstep', '.4f')} | "
            f"imagined return {display('Rollout/imagined_return_mean', '.3f')} | "
            f"fps {scalars['Perf/total_fps']:.0f}",
            flush=True,
        )

    # ------------------------------------------------------------------ evaluation

    @torch.no_grad()
    def evaluate_test_set(self) -> dict[str, float]:
        """Track every test motion once from its first frame without noise or early termination.

        Same protocol and success criterion as ``OnPolicyRunner.evaluate_policy`` (inference-mode policy, metrics
        averaged over each motion, a motion fails if a metric of ``success_metric_dict`` exceeds its threshold),
        with the test motions split across ranks.
        """
        env = self.env.unwrapped
        command = env.command_manager.get_term(self.command_name)
        if not command.has_test_set:
            return {}
        self.policy.eval()
        self._set_env_is_evaluating(test_set=True)
        action_term = env.action_manager.get_term("joint_pos")
        noise_std, action_term.noise_std = action_term.noise_std, 0.0

        lengths = command.time_totals
        motion_range = torch.argsort(lengths)[self.gpu_global_rank :: self.gpu_world_size]
        keys = self.eval_metric_keys
        sums = torch.zeros(len(motion_range), len(keys), device=self.device)
        maxs = torch.zeros(len(motion_range), len(keys), device=self.device)
        steps = torch.clamp(lengths[motion_range], max=self.eval_max_steps or 10**9)
        for i in range(0, len(motion_range), self.env.num_envs):
            ids = motion_range[i : i + self.env.num_envs]
            k = len(ids)
            command.motion_ids[:k] = ids
            command.motion_ids[k:] = ids[0]
            obs, _ = self.env.reset()
            limit = steps[i : i + k]
            for t in range(int(limit.max())):
                obs, _, _, _ = self.env.step(self.policy.act_inference(obs.to(self.device)))
                active = (t < limit)[:, None]
                vals = torch.stack([command.metrics[key][:k] for key in keys], dim=-1)
                sums[i : i + k] += vals * active
                maxs[i : i + k] = torch.where(active, torch.maximum(maxs[i : i + k], vals), maxs[i : i + k])
        means = sums / steps[:, None]
        failed = torch.zeros(len(motion_range), dtype=torch.bool, device=self.device)
        for key, thr in self.success_metric_dict.items():
            failed |= maxs[:, keys.index(key)] > thr

        # Aggregate over ranks, overall and per dataset (motion-name prefix before '/').
        names = command.motion_names
        groups = sorted({names[j].split("/")[0] for j in range(len(names))})
        group_of = torch.tensor(
            [groups.index(names[j].split("/")[0]) for j in motion_range.tolist()], device=self.device
        )
        table = torch.zeros(len(groups) + 1, 2 + len(keys), dtype=torch.float64, device=self.device)
        for gi in range(len(groups) + 1):
            sel = torch.ones_like(failed) if gi == len(groups) else group_of == gi
            table[gi, 0] = sel.sum()
            table[gi, 1] = (~failed & sel).sum()
            table[gi, 2:] = means[sel].sum(0)
        table = self._allreduce_sum(table)
        out = {}
        for gi, gname in enumerate(groups + ["all"]):
            n = float(table[gi, 0])
            if n == 0:
                continue
            prefix = "" if gname == "all" else f"{gname}/"
            out[f"{prefix}success_rate"] = float(table[gi, 1]) / n
            for j, key in enumerate(keys):
                out[f"{prefix}{key}"] = float(table[gi, 2 + j]) / n

        action_term.noise_std = noise_std
        self._set_env_no_evaluating(test_set=True)
        self.policy.train()
        return out

    # ------------------------------------------------------------------ checkpoints

    def save(self, path: str, infos: dict | None = None) -> None:
        torch.save(
            {
                "model_state_dict": self.policy.state_dict(),
                "actor_optimizer_state_dict": self.alg.actor_optimizer.state_dict(),
                # A PPO critic optimizer state over the (untrained) transformer critic, for OnPolicyRunner.load.
                "critic_optimizer_state_dict": torch.optim.Adam(self.policy.critic_parameters).state_dict(),
                "iter": self.num_updates,
                "infos": infos,
                "supermimic": self.alg.state_dict() | {"env_steps": self.env_steps},
            },
            path,
        )

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None) -> dict:
        loaded = torch.load(path, weights_only=False, map_location=map_location)
        self.policy.load_state_dict(loaded["model_state_dict"])
        if "supermimic" in loaded:
            self.alg.load_state_dict(loaded["supermimic"], load_optimizer)
            self.env_steps = loaded["supermimic"].get("env_steps", 0)
        self.num_updates = loaded["iter"]
        self.current_learning_iteration = self.num_updates
        return loaded["infos"]

    def get_inference_policy(self, device: str | None = None):
        self.policy.eval()
        if device is not None:
            self.policy.to(device)
        return self.policy.act_inference

    def train_mode(self) -> None:
        self.policy.train()

    def eval_mode(self) -> None:
        self.policy.eval()
