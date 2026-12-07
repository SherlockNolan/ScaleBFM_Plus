"""Rollout statistics and scalar output for SuperMimic training."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch


EPISODE_WINDOW = 1000

UPDATE_TAGS = {
    "wm_loss": "Loss/world_model_loss",
    "wm_nse_1step": "Loss/world_model_nse_1step",
    "wm_nse_kstep": "Loss/world_model_nse_kstep",
    "wm_grad_norm": "Loss/world_model_grad_norm",
    "policy_loss": "Loss/policy_loss",
    "actor_grad_norm": "Loss/actor_grad_norm",
    "critic_loss": "Loss/value_loss",
    "critic_value_mean": "Loss/critic_value_mean",
    "critic_target_mean": "Loss/critic_target_mean",
    "wm_learning_rate": "Loss/world_model_learning_rate",
    "actor_learning_rate": "Loss/actor_learning_rate",
    "critic_learning_rate": "Loss/critic_learning_rate",
    "action_abs_mean": "Policy/imagined_action_abs_mean",
    "imag_return": "Rollout/imagined_return_mean",
    "imag_survival_H": "Rollout/imagined_horizon_survival_mean",
    "imag_done_mean": "Rollout/imagined_done_mean",
    "imag_truncated_frac": "Rollout/imagined_truncation_rate",
    "allreduce_ms/wm": "Perf/world_model_allreduce_ms_per_update",
    "allreduce_ms/actor": "Perf/actor_allreduce_ms_per_update",
    "allreduce_ms/critic": "Perf/critic_allreduce_ms_per_update",
}


class CollectionStatistics:
    """Device-side totals and a rolling table of completed episodes."""

    def __init__(self, env, max_step_reward: float, device: str):
        self.rewards = env.reward_manager
        self.terminations = env.termination_manager
        self.reward_names = tuple(self.rewards.active_terms)
        self.termination_names = tuple(self.terminations.active_terms)
        self.num_envs = env.num_envs
        self.step_dt = env.step_dt
        self.max_step_reward = max_step_reward
        self.episode_rewards = torch.zeros(env.num_envs, device=device)
        self.episode_lengths = torch.zeros_like(self.episode_rewards)
        self.episode_terms = torch.zeros(env.num_envs, len(self.reward_names), device=device)
        num_stats = 3 + len(self.reward_names) + len(self.termination_names)
        self.completed = torch.zeros(EPISODE_WINDOW, num_stats, device=device)
        self.completed_count = 0
        self.next_episode = 0
        self.vector_steps = 0
        self.step_terms = torch.zeros(len(self.reward_names), device=device)
        self.step_reward_and_action = torch.zeros(2, device=device)

    @torch.no_grad()
    def record_step(self, rewards: torch.Tensor, actions: torch.Tensor, reset_ids: torch.Tensor) -> None:
        # Isaac Lab stores the weighted terms divided by step duration. Integrate once when reporting.
        terms = self.rewards._step_reward
        self.episode_rewards.add_(rewards)
        self.episode_lengths.add_(1)
        self.episode_terms.add_(terms)
        self.step_terms.add_(terms.sum(dim=0))
        self.step_reward_and_action[0].add_(rewards.sum())
        self.step_reward_and_action[1].add_(torch.linalg.vector_norm(actions, dim=-1).sum())
        self.vector_steps += 1
        n = reset_ids.numel()
        if n:
            ids = reset_ids[-EPISODE_WINDOW:]
            returns, lengths = self.episode_rewards[ids], self.episode_lengths[ids]
            denominator = self.max_step_reward * lengths
            normalized = returns / denominator if self.max_step_reward > 0 else torch.zeros_like(returns)
            terminal_flags = [self.terminations.get_term(name)[ids] for name in self.termination_names]
            rows = torch.cat(
                (
                    torch.stack((returns, lengths, normalized), dim=1),
                    self.episode_terms[ids] * self.step_dt,
                    *(flag[:, None] for flag in terminal_flags),
                ),
                dim=1,
            )
            offset = min(len(ids), EPISODE_WINDOW - self.next_episode)
            self.completed[self.next_episode : self.next_episode + offset] = rows[:offset]
            self.completed[: len(ids) - offset] = rows[offset:]
            self.next_episode = (self.next_episode + len(ids)) % EPISODE_WINDOW
            self.completed_count = min(self.completed_count + len(ids), EPISODE_WINDOW)
            self.episode_rewards[reset_ids] = 0
            self.episode_lengths[reset_ids] = 0
            self.episode_terms[reset_ids] = 0

    def reset_partial_episodes(self) -> None:
        """An evaluator-triggered reset discards unfinished training episodes."""
        self.episode_rewards.zero_()
        self.episode_lengths.zero_()
        self.episode_terms.zero_()

    def drain(self, allreduce_sum) -> tuple[dict[str, float], int]:
        totals = torch.cat(
            (
                self.step_reward_and_action,
                self.step_terms * self.step_dt,
                self.completed[: self.completed_count].sum(dim=0),
            )
        ).to(torch.float64)
        counts = totals.new_tensor([self.num_envs * self.vector_steps, self.completed_count])
        step_count, completed_count, *values = allreduce_sum(torch.cat((counts, totals))).tolist()
        self.step_reward_and_action.zero_()
        self.step_terms.zero_()
        self.vector_steps = 0
        step_reward, step_action, *values = values
        reward_count = len(self.reward_names)
        scalars = {}
        if step_count:
            scalars["Reward/total_step_mean"] = step_reward / step_count
            scalars["Policy/action_norm_mean"] = step_action / step_count
            for name, value in zip(self.reward_names, values[:reward_count]):
                scalars[f"Reward/step/{name}_mean"] = value / step_count
        if completed_count:
            episode_reward, episode_length, normalized, *episode_terms = values[reward_count:]
            scalars["Train/mean_reward"] = episode_reward / completed_count
            scalars["Train/mean_episode_length"] = episode_length / completed_count
            if self.max_step_reward > 0:
                scalars["Metrics/Task/normalized_episode_return"] = normalized / completed_count
            for name, value in zip(self.reward_names, episode_terms[:reward_count]):
                scalars[f"Reward/episode/{name}_sum"] = value / completed_count
            for name, value in zip(self.termination_names, episode_terms[reward_count:]):
                scalars[f"Episode/termination/{name}_rate"] = value / completed_count
        return scalars, int(step_count)


def write_scalars(writer, metrics_path: Path | None, step: int, scalars: dict[str, float]) -> None:
    """Write the same finite scalars to TensorBoard and the run's JSONL stream."""
    finite = {tag: value for tag, value in scalars.items() if math.isfinite(value)}
    invalid = sorted(scalars.keys() - finite.keys())
    if invalid:
        print(f"[metrics] update={step} skipped non-finite metrics: {', '.join(invalid)}", flush=True)
    for tag, value in finite.items():
        writer.add_scalar(tag, value, step)
    if metrics_path is not None and finite:
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"step": step, "scalars": finite}, allow_nan=False) + "\n")
