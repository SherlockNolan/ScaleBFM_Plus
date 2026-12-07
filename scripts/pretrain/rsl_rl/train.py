# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import os

# Optionally preload another NCCL before torch is imported (RTX 5090: the NCCL 2.26 bundled with torch 2.7 raises
# illegal memory accesses with more than 2 ranks). /isaac-sim/python.sh overwrites LD_PRELOAD, so use ctypes.
if os.environ.get("SCALETRACK_NCCL_LIB"):
    import ctypes

    ctypes.CDLL(os.environ["SCALETRACK_NCCL_LIB"], mode=ctypes.RTLD_GLOBAL)

import argparse
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--motion_file", type=str, required=True, help="The name of the motion file.")
parser.add_argument("--test_motion_file", type=str, default="", help="The name of the motion file for test set.")
parser.add_argument("--run-dir", type=Path, help="Output directory for a managed experiment.")
parser.add_argument("--checkpoint-file", type=Path, help="Explicit checkpoint path to resume.")
parser.add_argument("--distributed", action="store_true", default=False, help="Distributed training.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import scaletrack.tasks  # noqa: F401

from my_rsl_rl.runners.on_policy_runner import OnPolicyRunner
from my_rsl_rl.runners.supermimic_runner import SuperMimicRunner
from my_rsl_rl.runners.ppo_benchmark_runner import PPOBenchmarkRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
        agent_cfg.device = args_cli.device

    if hasattr(env_cfg.commands.motion, "motion_lib_dir"):
        # SuperMimic tasks read packed motion libraries (directories made by pack_motion_library.py)
        env_cfg.commands.motion.motion_lib_dir = args_cli.motion_file
        env_cfg.commands.motion.test_motion_lib_dir = args_cli.test_motion_file
    else:
        env_cfg.commands.motion.motion_file = args_cli.motion_file
        env_cfg.commands.motion.test_motion_file = args_cli.test_motion_file

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.global_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

        gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        gpu_global_rank = int(os.getenv("RANK", "0"))
        gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        assert gpu_world_size > 1, f"You have enabled distributed training but there is only {gpu_world_size} GPUs detected!"
        
        # weishuai: We init communication at the very beginning instead of the runner as the initialization of some environment components may need sync.
        torch.distributed.init_process_group(backend="nccl", rank=gpu_global_rank, world_size=gpu_world_size)
        torch.cuda.set_device(gpu_local_rank)
        print(
            f"[distributed] rank={gpu_global_rank}/{gpu_world_size} local_rank={gpu_local_rank} "
            f"seed={seed} num_envs={env_cfg.scene.num_envs}",
            flush=True,
        )

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    # log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # if agent_cfg.run_name:
    #     log_dir += f"_{agent_cfg.run_name}"
    log_dir = str(args_cli.run_dir) if args_cli.run_dir else os.path.join(log_root_path, agent_cfg.run_name)
    rank_zero = not args_cli.distributed or gpu_global_rank == 0
    agent_dict = agent_cfg.to_dict()
    if args_cli.run_dir and agent_cfg.class_name == "SuperMimicRunner":
        agent_dict["managed_run_layout"] = True
    if args_cli.run_dir and rank_zero:
        dump_yaml(os.path.join(log_dir, "config.yaml"), {
            "task": args_cli.task,
            "environment": env_cfg.to_dict(),
            "agent": agent_dict,
            "checkpoint_file": str(args_cli.checkpoint_file) if args_cli.checkpoint_file else None,
        })

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # create runner from rsl-rl
    runner_class = {
        "SuperMimicRunner": SuperMimicRunner,
        "PPOBenchmarkRunner": PPOBenchmarkRunner,
        "OnPolicyRunner": OnPolicyRunner,
    }[agent_cfg.class_name]
    try:
        runner = runner_class(env, agent_dict, log_dir=log_dir, device=agent_cfg.device)
        if not args_cli.run_dir and rank_zero:
            dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
            dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
        runner.add_git_repo_to_log(__file__)
        resume_path = args_cli.checkpoint_file
        if resume_path is None and agent_cfg.resume:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        if resume_path is not None:
            print(f"[INFO] Loading model checkpoint from {resume_path}")
            runner.load(str(resume_path))
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
    # Kit's fast shutdown exits the process; let Python propagate training exceptions before it.
    simulation_app.close()
