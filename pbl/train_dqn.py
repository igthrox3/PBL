import argparse
from pathlib import Path

import numpy as np

from models.dqn import DEFAULT_CHECKPOINT_PATH, DQNAgent
from models.dqn_env import TrafficEnvPBL


def train(
    episodes=500,
    steps_per_episode=500,
    save_path=DEFAULT_CHECKPOINT_PATH,
    log_every=10,
):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    env = TrafficEnvPBL(max_steps=steps_per_episode, seed=0)
    agent = DQNAgent(state_dim=env.state_dim, n_actions=env.n_actions)

    rewards_log, queue_log, wait_log, throughput_log = [], [], [], []

    for ep in range(episodes):
        state = env.reset(seed=ep)
        ep_reward = 0.0
        done = False
        while not done:
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            ep_reward += reward

        agent.decay_epsilon()
        m = env.metrics()
        rewards_log.append(ep_reward)
        queue_log.append(m["avg_queue"])
        wait_log.append(m["avg_wait_per_step"])
        throughput_log.append(m["total_throughput"])

        if (ep + 1) % log_every == 0 or ep == 0:
            recent_r = float(np.mean(rewards_log[-log_every:]))
            recent_q = float(np.mean(queue_log[-log_every:]))
            recent_w = float(np.mean(wait_log[-log_every:]))
            print(
                f"ep {ep+1:4d}/{episodes} | reward {recent_r:9.1f} "
                f"| avg_queue {recent_q:5.2f} | avg_wait {recent_w:6.1f} "
                f"| eps {agent.eps:.3f} | throughput {m['total_throughput']}"
            )

    agent.save(save_path)
    print(f"saved -> {save_path}")

    log_path = save_path.parent / "dqn_log.npz"
    np.savez(
        log_path,
        rewards=rewards_log,
        avg_queue=queue_log,
        avg_wait=wait_log,
        throughput=throughput_log,
    )
    print(f"logs  -> {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN for 4-phase PBL traffic simulation")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", type=str, default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    train(
        episodes=args.episodes,
        steps_per_episode=args.steps,
        save_path=args.out,
        log_every=args.log_every,
    )
