import argparse
from pathlib import Path

import numpy as np

from models.dqn import DEFAULT_CHECKPOINT_PATH


DEFAULT_LOG_PATH = DEFAULT_CHECKPOINT_PATH.parent / "dqn_log.npz"
MAX_POINTS = 500


def plot(agent_name="dqn", log_path=DEFAULT_LOG_PATH, output_path=None):
    if agent_name != "dqn":
        raise ValueError("PBL training logs are currently available for dqn only")

    log_path = Path(log_path)
    if output_path is None:
        output_path = log_path.with_name(f"{agent_name}_curves.png")
    output_path = Path(output_path)

    with np.load(log_path) as data:
        required_metrics = ("rewards", "avg_queue", "avg_wait", "throughput")
        missing_metrics = [key for key in required_metrics if key not in data]
        if missing_metrics:
            raise ValueError(
                f"Training log {log_path} is missing: {', '.join(missing_metrics)}"
            )
        metrics = {key: np.asarray(data[key]) for key in required_metrics}

    lengths = {len(values) for values in metrics.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError(f"Training log {log_path} must contain aligned episode data")
    episode_count = next(iter(lengths))
    start_index = max(0, episode_count - MAX_POINTS)
    episodes = np.arange(start_index, episode_count)

    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 4, figsize=(18, 4))
    charts = (
        ("rewards", "Episode reward", "tab:blue"),
        ("avg_queue", "Average queue length", "tab:orange"),
        ("avg_wait", "Average waiting time / step", "tab:green"),
        ("throughput", "Episode throughput", "tab:purple"),
    )
    for axis, (key, title, color) in zip(axes, charts):
        axis.plot(episodes, metrics[key][start_index:], color=color)
        axis.set_title(title)
        axis.set_xlabel("episode")
        axis.grid(axis="y", alpha=0.3)

    figure.suptitle(f"Training curves - {agent_name}")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=120)
    plt.close(figure)
    print(f"saved -> {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot PBL DQN training metrics")
    parser.add_argument("--agent", choices=["dqn"], default="dqn")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.agent, args.log, args.output)
