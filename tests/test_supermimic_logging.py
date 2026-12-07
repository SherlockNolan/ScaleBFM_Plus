import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from my_rsl_rl.runners.supermimic_logging import CollectionStatistics, EPISODE_WINDOW, write_scalars


class SuperMimicLoggingTest(unittest.TestCase):
    def test_episode_and_step_totals(self):
        reward_manager = SimpleNamespace(active_terms=["tracking", "effort"])
        flags = {"bad_pose": torch.tensor([True, False]), "motion_end": torch.tensor([True, True])}
        env = SimpleNamespace(
            num_envs=2,
            step_dt=0.1,
            reward_manager=reward_manager,
            termination_manager=SimpleNamespace(active_terms=list(flags), get_term=flags.__getitem__),
        )
        statistics = CollectionStatistics(env, max_step_reward=1.0, device="cpu")
        actions = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
        reward_manager._step_reward = torch.tensor([[10.0, 0.0], [8.0, -3.0]])
        statistics.record_step(torch.tensor([1.0, 0.5]), actions, torch.empty(0, dtype=torch.long))
        first, count = statistics.drain(lambda tensor: tensor)
        self.assertEqual(count, 2)
        self.assertNotIn("Train/mean_reward", first)
        self.assertAlmostEqual(first["Reward/total_step_mean"], 0.75)
        self.assertAlmostEqual(first["Policy/action_norm_mean"], 2.5)

        reward_manager._step_reward = torch.tensor([[10.0, -5.0], [0.0, -5.0]])
        statistics.record_step(torch.tensor([0.5, -0.5]), actions, torch.tensor([0, 1]))
        second, count = statistics.drain(lambda tensor: 2 * tensor)
        self.assertEqual(count, 4)
        self.assertAlmostEqual(second["Reward/total_step_mean"], 0.0)
        self.assertAlmostEqual(second["Train/mean_reward"], 0.75)
        self.assertAlmostEqual(second["Train/mean_episode_length"], 2.0)
        self.assertAlmostEqual(second["Episode/termination/bad_pose_rate"], 0.5)
        self.assertAlmostEqual(second["Episode/termination/motion_end_rate"], 1.0)
        self.assertAlmostEqual(second["Reward/episode/tracking_sum"], 1.4, places=6)
        self.assertAlmostEqual(second["Reward/episode/effort_sum"], -0.65, places=6)

    def test_episode_window_and_tensorboard_readback(self):
        n = EPISODE_WINDOW + 2
        env = SimpleNamespace(
            num_envs=n,
            step_dt=1.0,
            reward_manager=SimpleNamespace(active_terms=["tracking"]),
            termination_manager=SimpleNamespace(active_terms=[]),
        )
        statistics = CollectionStatistics(env, max_step_reward=1.0, device="cpu")
        actions, reset_ids = torch.zeros(n, 1), torch.arange(n)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train.jsonl"
            with SummaryWriter(log_dir=str(root / "tensorboard")) as writer:
                for update, reward in ((3, 1.0), (6, 2.0)):
                    rewards = torch.full((n,), reward)
                    rewards[:2] = 999.0
                    env.reward_manager._step_reward = rewards[:, None]
                    statistics.record_step(rewards, actions, reset_ids)
                    scalars, _ = statistics.drain(lambda tensor: tensor)
                    self.assertAlmostEqual(scalars["Train/mean_reward"], reward)
                    scalars["Loss/invalid"] = float("nan")
                    write_scalars(writer, path, update, scalars)
            tensorboard = EventAccumulator(str(root / "tensorboard")).Reload()
            rows = [json.loads(row) for row in path.read_text().splitlines()]
            self.assertNotIn("Loss/invalid", tensorboard.Tags()["scalars"])
            self.assertEqual(set(tensorboard.Tags()["scalars"]), set(rows[0]["scalars"]))
            self.assertEqual([row["step"] for row in rows], [3, 6])
            values = [(event.step, event.value) for event in tensorboard.Scalars("Train/mean_reward")]
            self.assertEqual(values, [(3, 1.0), (6, 2.0)])
