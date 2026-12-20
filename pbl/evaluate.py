import argparse
from pathlib import Path

import numpy as np

from models.dqn import DEFAULT_CHECKPOINT_PATH, DQNAgent
from models.dqn_env import (
    ACTION_KEEP,
    ACTION_SWITCH,
    DIRECTIONS,
    TrafficEnvPBL,
    loadScenarioArrivalRates,
)
from models.webster import computeWebsterTimings, loadSaturationFlow


DEFAULT_OUTPUT_PATH = DEFAULT_CHECKPOINT_PATH.parent / "model_evaluation.png"
FIXED_GREEN_SECONDS = 30
METRICS = (
    ("avg_queue", "Average queue length"),
    ("avg_wait", "Average waiting time / step"),
    ("max_queue", "Maximum queue (single lane)"),
    ("throughput", "Total throughput"),
)
MODEL_LABELS = {
    "fixed_cycle": "C-Fixed Signal",
    "dqn": "Deep Q-Learning",
    "webster": "Webster Model",
}
CONSOLE_MODEL_LABELS = {
    "fixed_cycle": "C-Fixed",
    "dqn": "DQN",
    "webster": "Webster",
}
MODEL_COLORS = {
    "fixed_cycle": "#888888",
    "dqn": "#2ca02c",
    "webster": "#e07b39",
}


class FixedCyclePolicy:
    def act(self, state, env):
        return (
            ACTION_SWITCH
            if env.time_in_green >= FIXED_GREEN_SECONDS
            else ACTION_KEEP
        )


class WebsterPolicy:
    def __init__(self, arrival_rates, saturation_flow):
        self.arrival_rates = {
            direction: float(rate)
            for direction, rate in zip(DIRECTIONS, arrival_rates)
        }
        self.saturation_flow = saturation_flow
        self.reference_cycle_seconds = 52.0
        self.green_times = {}
        self._update_timings()

    def _update_timings(self, queues=None):
        timings = computeWebsterTimings(
            self.arrival_rates,
            self.saturation_flow,
            queueCounts=queues,
            referenceCycleSeconds=self.reference_cycle_seconds,
        )
        self.green_times = timings["greens"]
        self.reference_cycle_seconds = timings["cycle_seconds"]

    def act(self, state, env):
        return (
            ACTION_SWITCH
            if env.time_in_green >= self.green_times[env.phase]
            else ACTION_KEEP
        )

    def on_step(self, env, previous_phase):
        if previous_phase == len(DIRECTIONS) - 1 and env.phase == 0:
            queues = {
                direction: int(env.queues[index])
                for index, direction in enumerate(DIRECTIONS)
            }
            self._update_timings(queues)


class DQNPolicy:
    def __init__(self, agent):
        self.agent = agent

    def act(self, state, env):
        return self.agent.act(state, greedy=True)


def run_episode(env, policy, seed):
    state = env.reset(seed=seed)
    total_reward = 0.0
    done = False
    while not done:
        previous_phase = env.phase
        action = policy.act(state, env)
        state, reward, done, _ = env.step(action)
        on_step = getattr(policy, "on_step", None)
        if on_step is not None:
            on_step(env, previous_phase)
        total_reward += reward
    return total_reward, env.metrics()


def evaluate(
    n_episodes=20,
    steps_per_episode=500,
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
    show_statistics=True,
    show_bar_values=True,
):
    if n_episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if steps_per_episode <= 0:
        raise ValueError("steps must be greater than zero")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No trained DQN checkpoint found at {checkpoint_path}. "
            "Run train_dqn.py first."
        )

    scenario_rates = loadScenarioArrivalRates()
    first_scenario_rates = next(iter(scenario_rates.values()))
    base_env = TrafficEnvPBL(
        max_steps=steps_per_episode,
        arrival_rates=first_scenario_rates,
    )
    agent = DQNAgent(
        state_dim=base_env.state_dim,
        n_actions=base_env.n_actions,
    )
    agent.load(checkpoint_path)
    agent.eps = 0.0

    saturation_flow = loadSaturationFlow()
    all_results = {}
    for scenario_name, rates in scenario_rates.items():
        env = TrafficEnvPBL(
            max_steps=steps_per_episode,
            arrival_rates=rates,
        )
        policy_factories = {
            "fixed_cycle": FixedCyclePolicy,
            "dqn": lambda: DQNPolicy(agent),
            "webster": lambda: WebsterPolicy(rates, saturation_flow),
        }
        scenario_results = {
            name: {
                "reward": [],
                "avg_queue": [],
                "avg_wait": [],
                "throughput": [],
                "max_queue": [],
            }
            for name in policy_factories
        }
        for episode in range(n_episodes):
            seed = 10_000 + episode
            for name, create_policy in policy_factories.items():
                policy = create_policy()
                reward, metrics = run_episode(env, policy, seed)
                results = scenario_results[name]
                results["reward"].append(reward)
                results["avg_queue"].append(metrics["avg_queue"])
                results["avg_wait"].append(metrics["avg_wait_per_step"])
                results["throughput"].append(metrics["total_throughput"])
                results["max_queue"].append(metrics["max_queue"])

        all_results[scenario_name] = scenario_results
        if show_statistics:
            _print_scenario_results(scenario_name, scenario_results, n_episodes)

    _plot_results(
        all_results,
        output_path,
        steps_per_run=steps_per_episode,
        show_bar_values=show_bar_values,
    )
    return all_results


def _print_scenario_results(scenario_name, results, n_episodes):
    runDescription = (
        "one run per model"
        if n_episodes == 1
        else f"{n_episodes} runs per model"
    )
    print(f"\n=== {scenario_name.title()} traffic ({runDescription}) ===")
    print(
        f"{'agent':<8} {'reward':>10} {'avg_queue':>11} "
        f"{'max_queue':>11} {'avg_wait':>10} {'throughput':>12}"
    )
    print("-" * 67)
    for model_name, data in results.items():
        print(
            f"{CONSOLE_MODEL_LABELS[model_name]:<8} "
            f"{np.mean(data['reward']):>10.1f} "
            f"{np.mean(data['avg_queue']):>11.2f} "
            f"{np.mean(data['max_queue']):>11.1f} "
            f"{np.mean(data['avg_wait']):>10.2f} "
            f"{np.mean(data['throughput']):>12.1f}"
        )

    webster_queue = np.mean(results["webster"]["avg_queue"])
    if webster_queue > 0:
        dqn_queue = np.mean(results["dqn"]["avg_queue"])
        dqn_improvement = (
            (webster_queue - dqn_queue) / webster_queue * 100
        )
        print(
            f"  {CONSOLE_MODEL_LABELS['dqn']:<8} "
            f"{dqn_improvement:+6.1f}% queue reduction vs Webster"
        )

    fixed_queue = np.mean(results["fixed_cycle"]["avg_queue"])
    if fixed_queue > 0:
        webster_queue = np.mean(results["webster"]["avg_queue"])
        webster_improvement = (
            (fixed_queue - webster_queue) / fixed_queue * 100
        )
        print(
            f"  {CONSOLE_MODEL_LABELS['webster']:<8} "
            f"{webster_improvement:+6.1f}% queue reduction vs C-Fixed"
        )


def ask_show_bar_values():
    while True:
        try:
            answer = input(
                "Show numbers above the graph bars? [Y/n]: "
            ).strip().lower()
        except EOFError:
            return True

        if answer in ("", "y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please enter y or n.")


def _plot_results(
    all_results,
    output_path,
    steps_per_run=None,
    show_bar_values=True,
):
    import matplotlib.pyplot as plt

    scenarios = list(all_results)
    model_names = list(next(iter(all_results.values())))
    figure, axes = plt.subplots(1, len(METRICS), figsize=(11.5, 4.3))
    x = np.arange(len(scenarios))
    bar_width = 0.8 / len(model_names)
    for axis, (key, title) in zip(axes, METRICS):
        labeled_bars = []
        for model_index, model_name in enumerate(model_names):
            values = [
                np.mean(all_results[scenario][model_name][key])
                for scenario in scenarios
            ]
            offset = (model_index - (len(model_names) - 1) / 2) * bar_width
            bars = axis.bar(
                x + offset,
                values,
                bar_width,
                label=MODEL_LABELS[model_name],
                color=MODEL_COLORS[model_name],
            )
            labeled_bars.extend(zip(bars, values))
        if show_bar_values:
            axis.margins(y=0.16)
            y_range = axis.get_ylim()[1] - axis.get_ylim()[0]
            for bar, value in labeled_bars:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.025 * y_range,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#202020",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.82,
                        "pad": 0.8,
                    },
                )
        axis.set_xticks(x)
        axis.set_xticklabels([scenario.title() for scenario in scenarios])
        axis.set_title(title)
        axis.set_xlabel("Traffic level")
        axis.grid(axis="y", alpha=0.3)

    axes[0].legend(loc="upper left", fontsize=8)
    title = (
        f"Model comparison ({steps_per_run} seconds per run)"
        if steps_per_run is not None
        else "Model comparison across traffic scenarios"
    )
    figure.suptitle(title, fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=110)
    plt.close(figure)
    print(f"\nevaluation plot -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare PBL traffic signal models across scenarios"
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_PATH,
        help="trained DQN model path",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="evaluation chart output path",
    )
    bar_values = parser.add_mutually_exclusive_group()
    bar_values.add_argument(
        "--show-bar-values",
        dest="show_bar_values",
        action="store_true",
        help="show numbers above graph bars",
    )
    bar_values.add_argument(
        "--hide-bar-values",
        dest="show_bar_values",
        action="store_false",
        help="hide numbers above graph bars",
    )
    parser.set_defaults(show_bar_values=None)
    args = parser.parse_args()
    show_bar_values = (
        args.show_bar_values
        if args.show_bar_values is not None
        else ask_show_bar_values()
    )
    evaluate(
        n_episodes=args.episodes,
        steps_per_episode=args.steps,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        show_bar_values=show_bar_values,
    )
