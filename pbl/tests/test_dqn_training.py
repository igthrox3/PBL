from contextlib import redirect_stdout
import csv
from io import StringIO
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.dqn import DQNAgent
from models.dqn_env import ACTION_KEEP, ACTION_SWITCH, TrafficEnvPBL
from train_dqn import train


class DQNTrainingCheckpointTests(unittest.TestCase):
    def test_environment_reports_action_duration_and_reward_sequence(self):
        env = TrafficEnvPBL(
            max_steps=20,
            arrival_rates=[0.0, 0.0, 0.0, 0.0],
            saturation_flow=0.0,
            min_green=2,
            max_green=4,
            yellow_time=1,
            seed=1,
        )

        _, keep_reward, _, keep_info = env.step(ACTION_KEEP)
        self.assertEqual(keep_info["duration"], 1)
        self.assertEqual(len(keep_info["reward_sequence"]), 1)
        self.assertAlmostEqual(keep_reward, sum(keep_info["reward_sequence"]))

        _, switch_reward, _, switch_info = env.step(ACTION_SWITCH)
        self.assertEqual(switch_info["duration"], 3)
        self.assertEqual(len(switch_info["reward_sequence"]), 3)
        self.assertAlmostEqual(switch_reward, sum(switch_info["reward_sequence"]))

    def test_dqn_bootstrap_discount_uses_transition_duration(self):
        class CaptureLoss(torch.nn.Module):
            def forward(self, prediction, target):
                self.target = target.detach().clone()
                return torch.nn.functional.mse_loss(prediction, target)

        agent = DQNAgent(
            state_dim=13,
            n_actions=3,
            gamma=0.5,
            batch_size=1,
        )
        for parameter in agent.policy.parameters():
            torch.nn.init.zeros_(parameter)
        for parameter in agent.target.parameters():
            torch.nn.init.zeros_(parameter)
        with torch.no_grad():
            agent.target.net[-1].bias.fill_(2.0)
        capture_loss = CaptureLoss()
        agent.loss_fn = capture_loss

        state = np.zeros(13, dtype=np.float32)
        agent.update(state, 0, 1.0, state, False, duration=3)

        self.assertAlmostEqual(capture_loss.target.item(), 1.25)
        self.assertEqual(agent.buffer.buf[0][-1], 3)
        self.assertEqual(
            agent.last_update_diagnostics["sampled_transitions"][0]["buffer_age"],
            1,
        )
        self.assertGreaterEqual(
            agent.last_update_diagnostics["sampled_transitions"][0]["td_error"], 0.0
        )

    def test_training_logs_each_episode_by_default(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = StringIO()
            with redirect_stdout(output):
                train(
                    episodes=2,
                    steps_per_episode=10,
                    save_path=Path(temporary_directory) / "dqn.pt",
                    checkpoint_every=1,
                )

        self.assertRegex(output.getvalue(), r"ep\s+1/2")
        self.assertRegex(output.getvalue(), r"ep\s+2/2")
        self.assertIn("log_interval", output.getvalue())
        self.assertIn("total_time", output.getvalue())

    def test_checkpoint_restores_learning_state_and_rng(self):
        random.seed(23)
        np.random.seed(23)
        torch.manual_seed(23)
        agent = DQNAgent(state_dim=13, n_actions=3, batch_size=2)
        state = np.zeros(13, dtype=np.float32)
        next_state = np.ones(13, dtype=np.float32)
        agent.update(state, 1, 1.0, next_state, False)
        agent.update(next_state, 2, -1.0, state, True)
        agent.decay_epsilon()

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint = Path(temporary_directory) / "training.pt"
            agent.save_training_checkpoint(
                checkpoint,
                {
                    "completed_episodes": 4,
                    "steps_per_episode": 20,
                    "history": {"rewards": [1.0]},
                },
            )
            expected_random_values = (
                random.random(),
                np.random.random(),
                torch.rand(1),
            )

            restored = DQNAgent(state_dim=13, n_actions=3, batch_size=2)
            training_state = restored.load_training_checkpoint(checkpoint)

            self.assertEqual(restored.train_steps, agent.train_steps)
            self.assertEqual(len(restored.buffer), len(agent.buffer))
            self.assertEqual(
                [item[-1] for item in restored.buffer.buf],
                [item[-1] for item in agent.buffer.buf],
            )
            self.assertEqual(restored.eps, agent.eps)
            self.assertTrue(restored.opt.state)
            self.assertEqual(training_state["completed_episodes"], 4)
            self.assertEqual(random.random(), expected_random_values[0])
            self.assertEqual(np.random.random(), expected_random_values[1])
            self.assertTrue(torch.equal(torch.rand(1), expected_random_values[2]))

    def test_resuming_completed_batch_adds_requested_episodes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "dqn.pt"
            self.assertEqual(
                train(
                    episodes=1,
                    steps_per_episode=10,
                    save_path=output_path,
                    log_every=1,
                    checkpoint_every=1,
                ),
                1,
            )
            self.assertEqual(
                train(
                    episodes=2,
                    steps_per_episode=10,
                    save_path=output_path,
                    log_every=1,
                    resume=True,
                    checkpoint_every=1,
                ),
                3,
            )

            with np.load(output_path.parent / "dqn_log.npz") as logs:
                self.assertEqual(len(logs["rewards"]), 3)
                self.assertEqual(len(logs["log_interval_time_seconds"]), 3)
                self.assertEqual(len(logs["total_training_time_seconds"]), 3)
                self.assertTrue(np.all(logs["log_interval_time_seconds"] > 0.0))
                self.assertTrue(
                    np.all(np.diff(logs["total_training_time_seconds"]) >= 0.0)
                )
            audit_directories = list((output_path.parent / "audit").iterdir())
            self.assertEqual(len(audit_directories), 1)
            audit_directory = audit_directories[0]
            with (audit_directory / "episode_metrics.csv").open() as metrics_file:
                metrics_rows = list(csv.DictReader(metrics_file))
            self.assertEqual(len(metrics_rows), 3)
            self.assertTrue(
                all(
                    float(row["log_interval_time_seconds"]) > 0
                    for row in metrics_rows
                )
            )
            self.assertTrue(
                all(
                    float(row["total_training_time_seconds"]) > 0
                    for row in metrics_rows
                )
            )
            self.assertTrue(
                (
                    audit_directory
                    / "checkpoints"
                    / "episode_000003.pt"
                ).is_file()
            )
            with (audit_directory / "evaluation_trace.csv").open() as trace_file:
                scenarios = {
                    row["scenario"] for row in csv.DictReader(trace_file)
                }
            self.assertEqual(
                scenarios, {"light", "rush_hour", "asymmetric_jam"}
            )
            self.assertTrue(
                (
                    audit_directory
                    / "steps"
                    / "episode_000003.csv"
                ).is_file()
            )


if __name__ == "__main__":
    unittest.main()
