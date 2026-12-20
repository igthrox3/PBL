import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from analyze_dqn_audit import analyze_audit
from evaluate import (
    _plot_results,
    _print_scenario_results,
    ask_show_bar_values,
    evaluate,
)
from models.dqn import DQNAgent
from plot_training import plot


class AnalysisToolsTests(unittest.TestCase):
    def test_evaluation_queue_reduction_references_dqn_to_webster(self):
        results = {
            "fixed_cycle": {
                "reward": [0],
                "avg_queue": [10],
                "avg_wait": [1],
                "throughput": [100],
                "max_queue": [20],
            },
            "dqn": {
                "reward": [0],
                "avg_queue": [4],
                "avg_wait": [1],
                "throughput": [100],
                "max_queue": [10],
            },
            "webster": {
                "reward": [0],
                "avg_queue": [5],
                "avg_wait": [1],
                "throughput": [100],
                "max_queue": [12],
            },
        }
        output = StringIO()
        with redirect_stdout(output):
            _print_scenario_results("low", results, 1)

        self.assertIn("DQN     +20.0% queue reduction vs Webster", output.getvalue())
        self.assertIn("Webster +50.0% queue reduction vs C-Fixed", output.getvalue())
        self.assertNotIn("DQN     +60.0%", output.getvalue())

    def test_bar_value_prompt_accepts_yes_and_no(self):
        with patch("builtins.input", side_effect=["y", "n", ""]):
            self.assertTrue(ask_show_bar_values())
            self.assertFalse(ask_show_bar_values())
            self.assertTrue(ask_show_bar_values())

    def test_audit_analysis_writes_trends_plot_and_evaluation_findings(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            audit = directory / "audit"
            audit.mkdir()
            fields = (
                "episode",
                "scenario",
                "reward",
                "avg_queue",
                "avg_wait",
                "throughput",
                "mean_sampled_td_error",
                "max_sampled_td_error",
                "weight_drift_l2",
                "online_target_parameter_gap_l2",
                "hidden_layer_0_dormant_neuron_ratio",
                "hidden_layer_1_dormant_neuron_ratio",
                "replay_action_keep_fraction",
                "replay_action_switch_fraction",
                "replay_action_jump_fraction",
            )
            metrics_path = audit / "episode_metrics.csv"
            with metrics_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                for episode, queue in enumerate((5, 6, 8, 10), start=1):
                    writer.writerow(
                        {
                            "episode": episode,
                            "scenario": "low",
                            "reward": -queue * 10,
                            "avg_queue": queue,
                            "avg_wait": queue * 2,
                            "throughput": 100,
                            "mean_sampled_td_error": 2,
                            "max_sampled_td_error": 10,
                            "weight_drift_l2": 1,
                            "online_target_parameter_gap_l2": 0.1,
                            "hidden_layer_0_dormant_neuron_ratio": 0.2,
                            "hidden_layer_1_dormant_neuron_ratio": 0.3,
                            "replay_action_keep_fraction": 0.8,
                            "replay_action_switch_fraction": 0.1,
                            "replay_action_jump_fraction": 0.1,
                        }
                    )

            worst_path = audit / "top_worst_transitions.csv"
            with worst_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=(
                        "episode",
                        "action_name",
                        "td_error",
                        "buffer_age_transitions",
                        "reward",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "episode": 4,
                        "action_name": "switch",
                        "td_error": 15,
                        "buffer_age_transitions": 2,
                        "reward": -1,
                    }
                )

            evaluation = directory / "evaluation.txt"
            evaluation.write_text(
                "=== Low traffic (2 episodes) ===\n"
                "agent reward avg_queue max_queue avg_wait throughput\n"
                "C-Fixed -100 10 20 30 100\n"
                "DQN -80 8 18 25 110\n"
                "Webster -75 7 15 20 115\n",
                encoding="utf-8",
            )

            report_path = analyze_audit(
                audit, window=2, evaluation_path=evaluation
            )

            report = report_path.read_text(encoding="utf-8")
            self.assertIn("worsened", report)
            self.assertIn("Low:", report)
            self.assertIn("training_diagnostics.png", report)
            self.assertTrue(report_path.with_name("training_diagnostics.png").is_file())

    def test_evaluate_runs_all_models_and_saves_chart(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            checkpoint = directory / "dqn.pt"
            chart = directory / "evaluation.png"
            DQNAgent(state_dim=13, n_actions=3).save(checkpoint)

            with patch("evaluate._print_scenario_results") as printSummary:
                results = evaluate(
                    n_episodes=1,
                    steps_per_episode=20,
                    checkpoint_path=checkpoint,
                    output_path=chart,
                    show_statistics=False,
                )
            printSummary.assert_not_called()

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

    def test_evaluation_chart_bar_values_can_be_hidden(self):
        results = {
            "low": {
                model: {
                    "avg_queue": [1.0],
                    "avg_wait": [2.0],
                    "max_queue": [3.0],
                    "throughput": [4.0],
                }
                for model in ("fixed_cycle", "dqn", "webster")
            }
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            chart = Path(temporary_directory) / "evaluation.png"
            with patch("matplotlib.pyplot.subplots", wraps=plt.subplots) as subplots:
                _plot_results(results, chart, show_bar_values=False)

            figure = subplots.return_value[0]
            self.assertTrue(all(len(axis.texts) == 0 for axis in figure.axes))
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

    def test_plot_training_shows_only_latest_500_episodes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            log_path = directory / "dqn_log.npz"
            metrics = {
                "rewards": np.arange(650),
                "avg_queue": np.arange(650),
                "avg_wait": np.arange(650),
                "throughput": np.arange(650),
            }
            np.savez(log_path, **metrics)

            with patch("matplotlib.pyplot.subplots", wraps=plt.subplots) as subplots:
                plot(log_path=log_path, output_path=directory / "curves.png")

            figure = subplots.return_value[0]
            for axis, key in zip(figure.axes, metrics):
                np.testing.assert_array_equal(
                    axis.lines[0].get_xdata(), np.arange(150, 650)
                )
                np.testing.assert_array_equal(
                    axis.lines[0].get_ydata(), metrics[key][150:]
                )


if __name__ == "__main__":
    unittest.main()
