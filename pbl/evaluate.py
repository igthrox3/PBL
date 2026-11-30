import argparse
from pathlib import Path

import numpy as np

from models.dqn import DEFAULT_CHECKPOINT_PATH, DQNAgent
from models.dqn_env import TrafficEnvPBL, loadScenarioArrivalRates


DEFAULT_OUTPUT_PATH = DEFAULT_CHECKPOINT_PATH.parent / "dqn_evaluation.png"
METRICS = (
    ("avg_queue", "Average queue length"),
    ("avg_wait", "Average waiting time / step"),
    ("max_queue", "Maximum queue (single lane)"),
    ("throughput", "Total throughput"),
)


def run_episode(env, agent, seed):
    state = env.reset(seed=seed)
    total_reward = 0.0
    done = False
    while not done:
        action = agent.act(state, greedy=True)
        state, reward, done, _ = env.step(action)
        total_reward += reward
    return total_reward, env.metrics()


def evaluate(
    n_episodes=20,
    steps_per_episode=500,
    checkpoint_path=DEFAULT_CHECKPOINT_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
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

    all_results = {}
    for scenario_name, rates in scenario_rates.items():
        env = TrafficEnvPBL(
            max_steps=steps_per_episode,
            arrival_rates=rates,
        )
        results = {
            "reward": [],
            "avg_queue": [],
            "avg_wait": [],
            "throughput": [],
            "max_queue": [],
        }
        for episode in range(n_episodes):
            reward, metrics = run_episode(env, agent, seed=10_000 + episode)
            results["reward"].append(reward)
            results["avg_queue"].append(metrics["avg_queue"])
            results["avg_wait"].append(metrics["avg_wait_per_step"])
            results["throughput"].append(metrics["total_throughput"])
            results["max_queue"].append(metrics["max_queue"])

        all_results[scenario_name] = results
        _print_scenario_results(scenario_name, results)

    _plot_results(all_results, output_path)
    return all_results


def _print_scenario_results(scenario_name, results):
    print(f"\n=== {scenario_name.title()} traffic ({len(results['reward'])} episodes) ===")
    print(
        f"{'agent':<8} {'reward':>10} {'avg_queue':>11} "
        f"{'max_queue':>11} {'avg_wait':>10} {'throughput':>12}"
    )
    print("-" * 67)
    print(
        f"{'DQN':<8} "
        f"{np.mean(results['reward']):>10.1f} "
        f"{np.mean(results['avg_queue']):>11.2f} "
        f"{np.mean(results['max_queue']):>11.1f} "
        f"{np.mean(results['avg_wait']):>10.2f} "
        f"{np.mean(results['throughput']):>12.1f}"
    )


def _plot_results(all_results, output_path):
    import matplotlib.pyplot as plt

    scenarios = list(all_results)
    figure, axes = plt.subplots(1, len(METRICS), figsize=(18, 5))
    for axis, (key, title) in zip(axes, METRICS):
        values = [np.mean(all_results[name][key]) for name in scenarios]
        bars = axis.bar(scenarios, values, color="#2ca02c")
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axis.set_title(title)
        axis.set_xlabel("traffic scenario")
        axis.grid(axis="y", alpha=0.3)

    figure.suptitle("DQN evaluation across traffic scenarios", fontsize=14)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=120)
    plt.close(figure)
    print(f"\nevaluation plot -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the trained DQN across PBL traffic scenarios"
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
    args = parser.parse_args()
    evaluate(
        n_episodes=args.episodes,
        steps_per_episode=args.steps,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
    )
