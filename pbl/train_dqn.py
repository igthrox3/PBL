import argparse
import os
import signal
from pathlib import Path

import numpy as np

from models.dqn import DEFAULT_CHECKPOINT_PATH, DQNAgent
from models.dqn_env import TrafficEnvPBL


def _training_checkpoint_path(save_path):
    return save_path.with_name(f"{save_path.stem}_training{save_path.suffix}")


def _save_logs(log_path, rewards, queues, waits, throughputs):
    temporary_path = log_path.with_name(log_path.name + ".tmp")
    try:
        with temporary_path.open("wb") as output:
            np.savez(
                output,
                rewards=rewards,
                avg_queue=queues,
                avg_wait=waits,
                throughput=throughputs,
            )
        os.replace(temporary_path, log_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def train(
    episodes=500,
    steps_per_episode=500,
    save_path=DEFAULT_CHECKPOINT_PATH,
    log_every=10,
    resume=False,
    checkpoint_every=10,
):
    if episodes <= 0:
        raise ValueError("episodes must be greater than zero")
    if steps_per_episode <= 0:
        raise ValueError("steps_per_episode must be greater than zero")
    if log_every <= 0:
        raise ValueError("log_every must be greater than zero")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be greater than zero")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    training_path = _training_checkpoint_path(save_path)
    log_path = save_path.parent / "dqn_log.npz"

    env = TrafficEnvPBL(max_steps=steps_per_episode, seed=0)
    agent = DQNAgent(state_dim=env.state_dim, n_actions=env.n_actions)
    history = {
        "rewards": [],
        "avg_queue": [],
        "avg_wait": [],
        "throughput": [],
    }
    completed_episodes = 0

    if resume:
        if not training_path.exists():
            raise FileNotFoundError(
                f"No resumable training checkpoint found at {training_path}. "
                "Start a new run without --resume."
            )
        training_state = agent.load_training_checkpoint(training_path)
        completed_episodes = training_state["completed_episodes"]
        history = training_state["history"]
        if training_state["steps_per_episode"] != steps_per_episode:
            raise ValueError(
                "Cannot resume with a different --steps value "
                f"(checkpoint: {training_state['steps_per_episode']}, "
                f"requested: {steps_per_episode})."
            )
        batch_status = training_state.get("batch_status", "complete")
        if batch_status == "complete":
            batch_target = completed_episodes + episodes
            print(
                f"starting another batch of {episodes} episodes "
                f"from checkpoint at episode {completed_episodes}"
            )
        elif batch_status in ("paused", "running"):
            batch_target = training_state["batch_target"]
            print(
                f"resuming the unfinished batch toward episode {batch_target} "
                f"(currently at {completed_episodes})"
            )
        else:
            raise ValueError(f"Unknown training batch status: {batch_status}")
        print(f"epsilon {agent.eps:.3f} | checkpoint {training_path}")
    else:
        batch_target = episodes

    stop_requested = False
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_pause(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\nPause requested; finishing this episode, then saving progress...")

    signal.signal(signal.SIGINT, request_pause)
    try:
        for episode_index in range(completed_episodes, batch_target):
            state = env.reset(seed=episode_index)
            episode_reward = 0.0
            done = False
            while not done:
                action = agent.act(state)
                next_state, reward, done, _ = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                episode_reward += reward

            agent.decay_epsilon()
            metrics = env.metrics()
            history["rewards"].append(episode_reward)
            history["avg_queue"].append(metrics["avg_queue"])
            history["avg_wait"].append(metrics["avg_wait_per_step"])
            history["throughput"].append(metrics["total_throughput"])
            completed_episodes = episode_index + 1

            if completed_episodes % log_every == 0 or completed_episodes == 1:
                recent_rewards = history["rewards"][-log_every:]
                recent_queues = history["avg_queue"][-log_every:]
                recent_waits = history["avg_wait"][-log_every:]
                print(
                    f"ep {completed_episodes:4d}/{batch_target} "
                    f"| reward {np.mean(recent_rewards):9.1f} "
                    f"| avg_queue {np.mean(recent_queues):5.2f} "
                    f"| avg_wait {np.mean(recent_waits):6.1f} "
                    f"| eps {agent.eps:.3f} "
                    f"| throughput {metrics['total_throughput']}"
                )

            should_save = (
                completed_episodes % checkpoint_every == 0
                or stop_requested
                or completed_episodes == batch_target
            )
            if should_save:
                if completed_episodes == batch_target:
                    batch_status = "complete"
                elif stop_requested:
                    batch_status = "paused"
                else:
                    batch_status = "running"
                training_state = {
                    "completed_episodes": completed_episodes,
                    "steps_per_episode": steps_per_episode,
                    "batch_target": batch_target,
                    "batch_status": batch_status,
                    "history": history,
                }
                agent.save_training_checkpoint(training_path, training_state)
                agent.save(save_path)
                _save_logs(
                    log_path,
                    history["rewards"],
                    history["avg_queue"],
                    history["avg_wait"],
                    history["throughput"],
                )
                print(
                    f"saved progress at episode {completed_episodes} "
                    f"-> {training_path}"
                )

            if stop_requested:
                print(
                    f"Paused safely after episode {completed_episodes}. "
                    "Run again with --resume to continue."
                )
                break
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)

    if completed_episodes == batch_target:
        print(
            f"batch complete at episode {completed_episodes} "
            f"| model -> {save_path}"
        )
    print(f"logs -> {log_path}")
    return completed_episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train or resume DQN for the PBL traffic simulation"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
        help="episodes to train in this batch",
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="save full training state every N completed episodes",
    )
    run_choice = parser.add_mutually_exclusive_group()
    run_choice.add_argument(
        "--resume",
        action="store_true",
        help="continue the saved run or add a new batch if it is complete",
    )
    run_choice.add_argument(
        "--new",
        action="store_true",
        help="start fresh instead of using an existing training checkpoint",
    )
    args = parser.parse_args()
    save_path = Path(args.out)
    training_path = _training_checkpoint_path(save_path)
    resume = args.resume
    if training_path.exists() and not args.resume and not args.new:
        while True:
            choice = input(
                f"Found {training_path}. Continue it [C] or start fresh "
                "(overwrites it on save) [N]? "
            ).strip().lower()
            if choice in ("c", "continue"):
                resume = True
                break
            if choice in ("n", "new"):
                resume = False
                break
            print("Please enter C to continue or N to start a new run.")
    train(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        save_path=save_path,
        log_every=args.log_every,
        resume=resume,
        checkpoint_every=args.checkpoint_every,
    )
