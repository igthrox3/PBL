from contextlib import redirect_stdout
from io import StringIO
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from models.dqn import DQNAgent
from train_dqn import train


class DQNTrainingCheckpointTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
