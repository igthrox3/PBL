import argparse
from collections import Counter
import json
import os
import signal
import time
from pathlib import Path

import numpy as np

from models.dqn import DEFAULT_CHECKPOINT_PATH, DQNAgent
from models.dqn_audit import (
    ACTION_NAMES,
    STATE_FEATURES,
    TrainingAudit,
    new_audit_directory,
)
from models.dqn_env import (
    MAX_QUEUE,
    MAX_STARVATION_NORM,
    MAX_WAIT_NORM,
    TrafficEnvPBL,
    loadScenarioArrivalRates,
)

TRAINING_SCENARIOS = ("low", "medium", "high")


def _training_checkpoint_path(save_path):
    return save_path.with_name(f"{save_path.stem}_training{save_path.suffix}")


def _save_logs(
    log_path,
    rewards,
    queues,
    waits,
    throughputs,
    log_interval_times,
    total_training_times,
):
    temporary_path = log_path.with_name(log_path.name + ".tmp")
    try:
        with temporary_path.open("wb") as output:
            np.savez(
                output,
                rewards=rewards,
                avg_queue=queues,
                avg_wait=waits,
                throughput=throughputs,
                log_interval_time_seconds=log_interval_times,
                total_training_time_seconds=total_training_times,
            )
        os.replace(temporary_path, log_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _format_elapsed(seconds):
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _normalized_state(queues, waits, since_last_green, time_in_green, max_green):
    return np.concatenate(
        [
            np.clip(np.asarray(queues) / float(MAX_QUEUE), 0.0, 1.0),
            np.clip(np.asarray(waits) / MAX_WAIT_NORM, 0.0, 1.0),
            np.clip(
                np.asarray(since_last_green) / MAX_STARVATION_NORM, 0.0, 1.0
            ),
            [min(float(time_in_green) / float(max_green), 1.0)],
        ]
    ).astype(np.float32)


def _run_deterministic_evaluations(agent, steps_per_episode, audit):
    configured_rates = loadScenarioArrivalRates()
    scenarios = (
        ("light", configured_rates["low"], 101),
        ("rush_hour", configured_rates["high"], 202),
        ("asymmetric_jam", np.array([0.10, 0.80, 0.10, 0.10]), 303),
    )
    trace_rows = []
    for scenario, rates, seed in scenarios:
        env = TrafficEnvPBL(
            max_steps=steps_per_episode,
            arrival_rates=rates,
            seed=seed,
        )
        state = env.reset(seed=seed)
        done = False
        decision_step = 0
        for index in range(env.step_count):
            queues = env.history["queues_by_direction"][index]
            waiting = env.history["waits_by_direction"][index]
            since_last_green = env.history["since_last_green"][index]
            time_in_green = env.history["time_in_green"][index]
            second_state = _normalized_state(
                queues,
                waiting,
                since_last_green,
                time_in_green,
                env.max_green,
            )
            trace_rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "decision_step": -1,
                    "sim_second": index + 1,
                    "phase": env.history["phase"][index],
                    "action": None,
                    "action_name": "forced_initial_green",
                    "state": json.dumps(second_state.tolist()),
                    "second_state": json.dumps(second_state.tolist()),
                    "next_state": json.dumps(second_state.tolist()),
                    "queues": json.dumps(queues.tolist()),
                    "waiting": json.dumps(waiting.tolist()),
                    "since_last_green": json.dumps(since_last_green.tolist()),
                    "time_in_green": time_in_green,
                    "throughput": env.history["throughput"][index],
                    "reward": env.history["reward"][index],
                    "done": False,
                }
            )
        while not done:
            inspection = agent.inspect_state(state)
            action = agent.act(state, greedy=True)
            next_state, _, done, info = env.step(action)
            applied_action = int(info["applied_action"])
            sensitivity = agent.feature_sensitivity(state, applied_action)
            for second in info["step_trace"]:
                second_state = _normalized_state(
                    second["queues"],
                    second["waiting"],
                    second["since_last_green"],
                    second["time_in_green"],
                    env.max_green,
                )
                trace_rows.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "decision_step": decision_step,
                        "sim_second": second["sim_second"],
                        "phase": second["phase"],
                        "action": applied_action,
                        "action_name": ACTION_NAMES[applied_action],
                        "state": json.dumps(state.tolist()),
                        "second_state": json.dumps(second_state.tolist()),
                        "next_state": json.dumps(next_state.tolist()),
                        "q_keep": inspection["q_values"][0],
                        "q_switch": inspection["q_values"][1],
                        "q_jump": inspection["q_values"][2],
                        "q_switch_minus_keep": (
                            inspection["q_values"][1] - inspection["q_values"][0]
                        ),
                        "chosen_action_feature_sensitivity": json.dumps(
                            sensitivity
                        ),
                        "most_sensitive_feature": STATE_FEATURES[
                            int(np.argmax(sensitivity))
                        ],
                        "most_sensitive_magnitude": float(max(sensitivity)),
                        "queues": json.dumps(second["queues"].tolist()),
                        "waiting": json.dumps(second["waiting"].tolist()),
                        "since_last_green": json.dumps(
                            second["since_last_green"].tolist()
                        ),
                        "time_in_green": second["time_in_green"],
                        "throughput": second["throughput"],
                        "reward": second["reward"],
                        "done": done,
                    }
                )
            state = next_state
            decision_step += 1
    audit.write_evaluation_trace(trace_rows)


def _episode_replay_metrics(transitions):
    counts = Counter(int(item[1]) for item in transitions)
    metrics = {
        "replay_size": len(transitions),
        "replay_action_keep_count": counts[0],
        "replay_action_switch_count": counts[1],
        "replay_action_jump_count": counts[2],
    }
    if transitions:
        metrics.update(
            {
                f"replay_action_{ACTION_NAMES[action]}_fraction": (
                    counts[action] / len(transitions)
                )
                for action in ACTION_NAMES
            }
        )
        states = np.stack([np.asarray(item[0]) for item in transitions])
        for index, feature in enumerate(STATE_FEATURES):
            metrics[f"replay_{feature}_mean"] = float(states[:, index].mean())
            metrics[f"replay_{feature}_std"] = float(states[:, index].std())
            for action, action_name in ACTION_NAMES.items():
                action_states = [
                    np.asarray(item[0])
                    for item in transitions
                    if int(item[1]) == action
                ]
                if action_states:
                    values = np.stack(action_states)[:, index]
                    metrics[f"replay_{action_name}_{feature}_mean"] = float(
                        values.mean()
                    )
                    metrics[f"replay_{action_name}_{feature}_std"] = float(
                        values.std()
                    )
                else:
                    metrics[f"replay_{action_name}_{feature}_mean"] = None
                    metrics[f"replay_{action_name}_{feature}_std"] = None
    return metrics


def train(
    episodes=500,
    steps_per_episode=500,
    save_path=DEFAULT_CHECKPOINT_PATH,
    log_every=1,
    resume=False,
    checkpoint_every=10,
    init_checkpoint=None,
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

    if resume and init_checkpoint is not None:
        raise ValueError("--init-checkpoint cannot be used with --resume")

    if init_checkpoint is not None:
        init_checkpoint = Path(init_checkpoint)
        if init_checkpoint.resolve() in (
            save_path.resolve(),
            training_path.resolve(),
        ):
            raise ValueError(
                "--init-checkpoint must be different from the output model "
                "and training checkpoint so the existing model is preserved"
            )

    env = TrafficEnvPBL(max_steps=steps_per_episode, seed=0)
    agent = DQNAgent(
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        lr=1e-4 if init_checkpoint is not None else 1e-3,
    )
    if init_checkpoint is not None:
        if not init_checkpoint.is_file():
            raise FileNotFoundError(
                f"Initial DQN checkpoint not found: {init_checkpoint}"
            )
        agent.load(init_checkpoint)
        agent.eps = 0.1
        print(
            f"fine-tuning from {init_checkpoint} with a fresh replay buffer "
            "and optimizer"
        )
    history = {
        "rewards": [],
        "avg_queue": [],
        "avg_wait": [],
        "throughput": [],
    }
    completed_episodes = 0
    training_state = {}

    if resume:
        if not training_path.exists():
            raise FileNotFoundError(
                f"No resumable training checkpoint found at {training_path}. "
                "Start a new run without --resume."
            )
        training_state = agent.load_training_checkpoint(training_path)
        completed_episodes = training_state["completed_episodes"]
        history = training_state["history"]
        saved_total_training_time = training_state.get(
            "total_training_time_seconds"
        )
        if saved_total_training_time is None:
            previous_times = history.get("total_training_time_seconds", [])
            saved_total_training_time = previous_times[-1] if previous_times else 0.0
        if saved_total_training_time is None or not np.isfinite(
            float(saved_total_training_time)
        ):
            saved_total_training_time = 0.0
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
        saved_total_training_time = 0.0

    history.setdefault(
        "log_interval_time_seconds", [float("nan")] * completed_episodes
    )
    history.setdefault(
        "total_training_time_seconds", [float("nan")] * completed_episodes
    )
    saved_audit_dir = training_state.get("audit_dir") if resume else None
    if saved_audit_dir and Path(saved_audit_dir).is_dir():
        audit_dir = Path(saved_audit_dir)
    else:
        audit_dir = new_audit_directory(save_path.parent)
    audit = TrainingAudit(audit_dir, audit_dir.name, resume=resume)
    initial_policy = training_state.get("initial_policy") if resume else None
    if initial_policy is None:
        initial_policy = {
            name: parameter.detach().cpu().clone()
            for name, parameter in agent.policy.state_dict().items()
        }

    stop_requested = False
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_pause(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("\nPause requested; finishing this episode, then saving progress...")

    signal.signal(signal.SIGINT, request_pause)
    training_started = time.perf_counter()
    last_episode_log_time = training_started
    last_progress_log_time = training_started
    try:
        for episode_index in range(completed_episodes, batch_target):
            scenario_name = TRAINING_SCENARIOS[
                episode_index % len(TRAINING_SCENARIOS)
            ]
            state = env.reset(seed=episode_index, scenario_name=scenario_name)
            episode_reward = 0.0
            done = False
            step_rows = []
            second_rows = []
            worst_transitions = []
            sampled_ages = []
            sampled_td_errors = []
            feature_sensitivities = []
            active_neurons = []
            decision_step = 0
            for index in range(env.step_count):
                second_rows.append(
                    {
                        "episode": episode_index + 1,
                        "decision_step": -1,
                        "sim_second": index + 1,
                        "scenario": env.scenario_name,
                        "action": None,
                        "action_name": "forced_initial_green",
                        "phase": env.history["phase"][index],
                        "queues": json.dumps(
                            env.history["queues_by_direction"][index].tolist()
                        ),
                        "waiting": json.dumps(
                            env.history["waits_by_direction"][index].tolist()
                        ),
                        "since_last_green": json.dumps(
                            env.history["since_last_green"][index].tolist()
                        ),
                        "time_in_green": env.history["time_in_green"][index],
                        "throughput": env.history["throughput"][index],
                        "reward": env.history["reward"][index],
                    }
                )
            while not done:
                sim_time_start = env.step_count
                phase_before = int(env.phase)
                time_in_green_before = env.time_in_green
                queues_before = env.queues.copy()
                waiting_before = env.waiting.copy()
                state_inspection = agent.inspect_state(state)
                for layer_index, activation in enumerate(
                    state_inspection["activations"]
                ):
                    active = np.asarray(activation) > 0.0
                    if layer_index == len(active_neurons):
                        active_neurons.append(np.zeros(active.shape, dtype=bool))
                    active_neurons[layer_index] |= active
                action = agent.act(state)
                next_state, reward, done, info = env.step(action)
                next_inspection = agent.inspect_state(next_state)
                discounted_reward = sum(
                    agent.gamma**second * step_reward
                    for second, step_reward in enumerate(info["reward_sequence"])
                )
                applied_action = int(info["applied_action"])
                sensitivity = agent.feature_sensitivity(state, applied_action)
                feature_sensitivities.append(sensitivity)
                transition_target = discounted_reward
                if not done:
                    transition_target += (
                        agent.gamma ** info["duration"]
                    ) * max(next_inspection["target_q_values"])
                transition_td_error = (
                    transition_target - state_inspection["q_values"][applied_action]
                )
                agent.update(
                    state,
                    applied_action,
                    discounted_reward,
                    next_state,
                    done,
                    duration=info["duration"],
                )
                update_diagnostics = agent.last_update_diagnostics
                if update_diagnostics:
                    sampled_ages.extend(
                        item["buffer_age"]
                        for item in update_diagnostics["sampled_transitions"]
                    )
                    sampled_td_errors.extend(
                        update_diagnostics["sampled_td_errors"]
                    )
                    worst_transitions = sorted(
                        worst_transitions
                        + update_diagnostics["sampled_transitions"],
                        key=lambda item: item["td_error"],
                        reverse=True,
                    )[:10]

                q_values = state_inspection["q_values"]
                target_q_values = state_inspection["target_q_values"]
                batch_errors = (
                    update_diagnostics["sampled_td_errors"]
                    if update_diagnostics
                    else []
                )
                step_rows.append(
                    {
                        "episode": episode_index + 1,
                        "decision_step": decision_step,
                        "sim_time_start": sim_time_start,
                        "sim_time_end": env.step_count,
                        "scenario": env.scenario_name,
                        "action": applied_action,
                        "action_name": ACTION_NAMES[applied_action],
                        "phase": phase_before,
                        "time_in_green": time_in_green_before,
                        "queues": json.dumps(queues_before.tolist()),
                        "waiting": json.dumps(waiting_before.tolist()),
                        "arrival_rates": json.dumps(env.arrival_rates.tolist()),
                        "state": json.dumps(state.tolist()),
                        "next_state": json.dumps(next_state.tolist()),
                        "q_keep": q_values[0],
                        "q_switch": q_values[1],
                        "q_jump": q_values[2],
                        "q_switch_minus_keep": q_values[1] - q_values[0],
                        "chosen_action_feature_sensitivity": json.dumps(sensitivity),
                        "most_sensitive_feature": STATE_FEATURES[
                            int(np.argmax(sensitivity))
                        ],
                        "most_sensitive_magnitude": float(max(sensitivity)),
                        "target_q_keep": target_q_values[0],
                        "target_q_switch": target_q_values[1],
                        "target_q_jump": target_q_values[2],
                        "discounted_reward": discounted_reward,
                        "environment_reward": reward,
                        "duration": info["duration"],
                        "done": done,
                        "transition_td_error": transition_td_error,
                        "batch_loss": (
                            update_diagnostics["loss"] if update_diagnostics else None
                        ),
                        "batch_gradient_norm": (
                            update_diagnostics["gradient_norm"]
                            if update_diagnostics
                            else None
                        ),
                        "batch_td_error_mean": (
                            float(np.mean(batch_errors)) if batch_errors else None
                        ),
                        "batch_td_error_max": (
                            float(np.max(batch_errors)) if batch_errors else None
                        ),
                    }
                )
                for second in info["step_trace"]:
                    second_rows.append(
                        {
                            "episode": episode_index + 1,
                            "decision_step": decision_step,
                            "sim_second": second["sim_second"],
                            "scenario": env.scenario_name,
                            "action": applied_action,
                            "action_name": ACTION_NAMES[applied_action],
                            "phase": second["phase"],
                            "queues": json.dumps(second["queues"].tolist()),
                            "waiting": json.dumps(second["waiting"].tolist()),
                            "since_last_green": json.dumps(
                                second["since_last_green"].tolist()
                            ),
                            "time_in_green": second["time_in_green"],
                            "throughput": second["throughput"],
                            "reward": second["reward"],
                        }
                    )
                state = next_state
                episode_reward += reward
                decision_step += 1

            agent.decay_epsilon()
            metrics = env.metrics()
            history["rewards"].append(episode_reward)
            history["avg_queue"].append(metrics["avg_queue"])
            history["avg_wait"].append(metrics["avg_wait_per_step"])
            history["throughput"].append(metrics["total_throughput"])
            completed_episodes = episode_index + 1
            transitions = list(agent.buffer.buf)
            episode_metrics = {
                "episode": completed_episodes,
                "scenario": env.scenario_name,
                "reward": episode_reward,
                "avg_queue": metrics["avg_queue"],
                "avg_wait": metrics["avg_wait_per_step"],
                "throughput": metrics["total_throughput"],
                "max_queue": metrics["max_queue"],
                "epsilon": agent.eps,
                "train_steps": agent.train_steps,
                "mean_sampled_td_error": (
                    float(np.mean(sampled_td_errors)) if sampled_td_errors else None
                ),
                "max_sampled_td_error": (
                    float(np.max(sampled_td_errors)) if sampled_td_errors else None
                ),
                "mean_sampled_buffer_age": (
                    float(np.mean(sampled_ages)) if sampled_ages else None
                ),
                "max_sampled_buffer_age": (
                    int(np.max(sampled_ages)) if sampled_ages else None
                ),
            }
            episode_metrics.update(agent.parameter_diagnostics(initial_policy))
            for layer_index, active in enumerate(active_neurons):
                episode_metrics[
                    f"hidden_layer_{layer_index}_dormant_neuron_ratio"
                ] = float(1.0 - active.mean())
            if feature_sensitivities:
                mean_sensitivity = np.mean(feature_sensitivities, axis=0)
                for feature, value in zip(STATE_FEATURES, mean_sensitivity):
                    episode_metrics[f"mean_action_sensitivity_{feature}"] = float(
                        value
                    )
            episode_metrics.update(_episode_replay_metrics(transitions))
            log_interval_time_seconds = (
                time.perf_counter() - last_episode_log_time
            )
            total_training_time_seconds = (
                saved_total_training_time
                + time.perf_counter()
                - training_started
            )
            history["log_interval_time_seconds"].append(
                log_interval_time_seconds
            )
            history["total_training_time_seconds"].append(
                total_training_time_seconds
            )
            episode_metrics[
                "log_interval_time_seconds"
            ] = log_interval_time_seconds
            episode_metrics[
                "total_training_time_seconds"
            ] = total_training_time_seconds
            audit.write_episode(
                completed_episodes,
                step_rows,
                second_rows,
                episode_metrics,
                worst_transitions,
            )
            audit.write_replay_snapshot(completed_episodes, transitions)
            last_episode_log_time = time.perf_counter()

            if completed_episodes % log_every == 0 or completed_episodes == 1:
                recent_rewards = history["rewards"][-log_every:]
                recent_queues = history["avg_queue"][-log_every:]
                recent_waits = history["avg_wait"][-log_every:]
                progress_log_time = time.perf_counter()
                progress_log_interval = (
                    progress_log_time - last_progress_log_time
                )
                progress_total_training_time = (
                    saved_total_training_time
                    + progress_log_time
                    - training_started
                )
                print(
                    f"ep {completed_episodes:4d}/{batch_target} "
                    f"| reward {np.mean(recent_rewards):9.1f} "
                    f"| avg_queue {np.mean(recent_queues):5.2f} "
                    f"| avg_wait {np.mean(recent_waits):6.1f} "
                    f"| eps {agent.eps:.3f} "
                    f"| throughput {metrics['total_throughput']} "
                    f"| log_interval {_format_elapsed(progress_log_interval)} "
                    f"| total_time {_format_elapsed(progress_total_training_time)}"
                )
                last_progress_log_time = time.perf_counter()

            should_save = (
                completed_episodes % checkpoint_every == 0
                or completed_episodes % 25 == 0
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
                    "audit_dir": str(audit_dir),
                    "initial_policy": initial_policy,
                    "total_training_time_seconds": total_training_time_seconds,
                }
                agent.save_training_checkpoint(training_path, training_state)
                agent.save(save_path)
                if (
                    completed_episodes % 25 == 0
                    or completed_episodes == batch_target
                    or stop_requested
                ):
                    audit.save_checkpoint(
                        completed_episodes, agent, training_state
                    )
                _save_logs(
                    log_path,
                    history["rewards"],
                    history["avg_queue"],
                    history["avg_wait"],
                    history["throughput"],
                    history["log_interval_time_seconds"],
                    history["total_training_time_seconds"],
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

    if completed_episodes > 0 and (
        completed_episodes == batch_target or stop_requested
    ):
        _run_deterministic_evaluations(agent, steps_per_episode, audit)

    if completed_episodes == batch_target:
        print(
            f"batch complete at episode {completed_episodes} "
            f"| model -> {save_path}"
        )
    print(f"logs -> {log_path}")
    print(f"audit -> {audit_dir}")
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
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="initialize a fresh fine-tuning run from an existing DQN model",
    )
    parser.add_argument("--log-every", type=int, default=1)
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
        init_checkpoint=args.init_checkpoint,
    )
