import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import evaluate
from models.dqn import DQNAgent
from plot_training import plot


class AnalysisToolsTests(unittest.TestCase):
    def test_evaluate_runs_all_models_and_saves_chart(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            checkpoint = directory / "dqn.pt"
            chart = directory / "evaluation.png"
            DQNAgent(state_dim=13, n_actions=3).save(checkpoint)

            results = evaluate(
                n_episodes=1,
                steps_per_episode=20,
                checkpoint_path=checkpoint,
                output_path=chart,
            )

            self.assertEqual(set(results), {"low", "medium", "high"})
            expected_models = {"fixed_cycle", "dqn", "webster"}
            for scenario_results in results.values():
                self.assertEqual(set(scenario_results), expected_models)
                self.assertTrue(
                    all(
                        len(model_results["reward"]) == 1
                        for model_results in scenario_results.values()
                    )
                )
            self.assertTrue(chart.is_file())

    def test_plot_training_saves_chart_from_training_log(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            log_path = directory / "dqn_log.npz"
            chart = directory / "dqn_curves.png"
            np.savez(
                log_path,
                rewards=[-10.0, -5.0],
                avg_queue=[4.0, 3.0],
                avg_wait=[8.0, 6.0],
                throughput=[10, 12],
            )

            self.assertEqual(plot(log_path=log_path, output_path=chart), chart)
            self.assertTrue(chart.is_file())


if __name__ == "__main__":
    unittest.main()
