import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from models.dqn_env import ACTION_JUMP, ACTION_KEEP, ACTION_SWITCH


ACTION_NAMES = {
    ACTION_KEEP: "keep",
    ACTION_SWITCH: "switch",
    ACTION_JUMP: "jump",
}

STATE_FEATURES = (
    "queue_right",
    "queue_down",
    "queue_left",
    "queue_up",
    "wait_right",
    "wait_down",
    "wait_left",
    "wait_up",
    "starvation_right",
    "starvation_down",
    "starvation_left",
    "starvation_up",
    "green_fraction",
)

STEP_FIELDS = (
    "episode",
    "decision_step",
    "sim_time_start",
    "sim_time_end",
    "scenario",
    "action",
    "action_name",
    "phase",
    "time_in_green",
    "queues",
    "waiting",
    "arrival_rates",
    "state",
    "next_state",
    "q_keep",
    "q_switch",
    "q_jump",
    "q_switch_minus_keep",
    "chosen_action_feature_sensitivity",
    "most_sensitive_feature",
    "most_sensitive_magnitude",
    "target_q_keep",
    "target_q_switch",
    "target_q_jump",
    "discounted_reward",
    "environment_reward",
    "duration",
    "done",
    "transition_td_error",
    "batch_loss",
    "batch_gradient_norm",
    "batch_td_error_mean",
    "batch_td_error_max",
)

SECOND_FIELDS = (
    "episode",
    "decision_step",
    "sim_second",
    "scenario",
    "action",
    "action_name",
    "phase",
    "queues",
    "waiting",
    "since_last_green",
    "time_in_green",
    "throughput",
    "reward",
)

TRANSITION_FIELDS = (
    "episode",
    "buffer_age_transitions",
    "action",
    "action_name",
    "reward",
    "duration",
    "done",
    "q_prediction",
    "q_target",
    "td_error",
    "state",
    "next_state",
)


def new_audit_directory(parent):
    root = Path(parent) / "audit"
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("training_%Y%m%dT%H%M%S.%fZ")
    output_dir = root / run_id
    output_dir.mkdir()
    return output_dir


class TrainingAudit:
    def __init__(self, output_dir, run_id, resume=False):
        self.output_dir = Path(output_dir)
        self.run_id = run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.steps_dir = self.output_dir / "steps"
        self.seconds_dir = self.output_dir / "seconds"
        self.snapshots_dir = self.output_dir / "replay_snapshots"
        self.checkpoints_dir = self.output_dir / "checkpoints"
        for directory in (
            self.steps_dir,
            self.seconds_dir,
            self.snapshots_dir,
            self.checkpoints_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

        manifest_path = self.output_dir / "manifest.json"
        if not resume or not manifest_path.exists():
            manifest = {
                "run_id": run_id,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "artifacts": {
                    "episode_metrics.csv": "One row of training and network metrics per episode.",
                    "steps/": "One row per DQN decision, including state, Q values, reward and TD diagnostics.",
                    "seconds/": "One row per simulated second, including per-direction queues, waits, phase and reward.",
                    "top_worst_transitions.csv": "Highest absolute sampled TD-error transitions for each episode.",
                    "replay_snapshots/": "Last 256 replay transitions at each episode boundary.",
                    "checkpoints/": "Resumable model, optimizer and replay snapshots every 25 episodes and at run end.",
                    "evaluation_trace.csv": "Fixed-seed deterministic evaluation traces for light, rush-hour and asymmetric-jam traffic.",
                },
            }
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )

    def _write_csv(self, path, rows, fields, append=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        needs_header = not append or not path.exists() or path.stat().st_size == 0
        with path.open(mode, newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            if needs_header:
                writer.writeheader()
            writer.writerows(rows)

    def _ensure_csv_fields(self, path, fields):
        path = Path(path)
        if not path.exists():
            return fields

        with path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            existing_fields = reader.fieldnames or []
            if all(field in existing_fields for field in fields):
                return existing_fields

            updated_fields = existing_fields + [
                field for field in fields if field not in existing_fields
            ]
            temporary_path = path.with_name(path.name + ".tmp")
            try:
                with temporary_path.open(
                    "w", newline="", encoding="utf-8"
                ) as output:
                    writer = csv.DictWriter(output, fieldnames=updated_fields)
                    writer.writeheader()
                    writer.writerows(reader)
                os.replace(temporary_path, path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
        return updated_fields

    def write_episode(self, episode, step_rows, second_rows, metrics, worst):
        self._write_csv(
            self.steps_dir / f"episode_{episode:06d}.csv",
            step_rows,
            STEP_FIELDS,
        )
        self._write_csv(
            self.seconds_dir / f"episode_{episode:06d}.csv",
            second_rows,
            SECOND_FIELDS,
        )
        metrics_path = self.output_dir / "episode_metrics.csv"
        metrics_fields = self._ensure_csv_fields(metrics_path, list(metrics))
        self._write_csv(
            metrics_path,
            [metrics],
            metrics_fields,
            append=True,
        )
        self._write_csv(
            self.output_dir / "top_worst_transitions.csv",
            [
                {
                    "episode": episode,
                    "buffer_age_transitions": item["buffer_age"],
                    "action": item["action"],
                    "action_name": ACTION_NAMES.get(item["action"], "unknown"),
                    "reward": item["reward"],
                    "duration": item["duration"],
                    "done": item["done"],
                    "q_prediction": item["q_prediction"],
                    "q_target": item["q_target"],
                    "td_error": item["td_error"],
                    "state": json.dumps(item["state"]),
                    "next_state": json.dumps(item["next_state"]),
                }
                for item in worst
            ],
            TRANSITION_FIELDS,
            append=True,
        )

    def write_replay_snapshot(self, episode, transitions):
        rows = []
        start = max(0, len(transitions) - 256)
        for index, transition in enumerate(transitions[start:], start=start):
            state, action, reward, next_state, done, duration = transition
            rows.append(
                {
                    "buffer_age_transitions": len(transitions) - index,
                    "action": int(action),
                    "action_name": ACTION_NAMES.get(int(action), "unknown"),
                    "reward": float(reward),
                    "duration": int(duration),
                    "done": bool(done),
                    "state": json.dumps(np.asarray(state).tolist()),
                    "next_state": json.dumps(np.asarray(next_state).tolist()),
                }
            )
        fields = (
            "buffer_age_transitions",
            "action",
            "action_name",
            "reward",
            "duration",
            "done",
            "state",
            "next_state",
        )
        self._write_csv(
            self.snapshots_dir / f"episode_{episode:06d}.csv", rows, fields
        )

    def save_checkpoint(self, episode, agent, training_state):
        path = self.checkpoints_dir / f"episode_{episode:06d}.pt"
        agent.save_training_checkpoint(path, training_state)
        return path

    def write_evaluation_trace(self, rows):
        fields = (
            "scenario",
            "seed",
            "decision_step",
            "sim_second",
            "phase",
            "action",
            "action_name",
            "state",
            "second_state",
            "next_state",
            "q_keep",
            "q_switch",
            "q_jump",
            "q_switch_minus_keep",
            "chosen_action_feature_sensitivity",
            "most_sensitive_feature",
            "most_sensitive_magnitude",
            "queues",
            "waiting",
            "since_last_green",
            "time_in_green",
            "throughput",
            "reward",
            "done",
        )
        path = self.output_dir / "evaluation_trace.csv"
        temporary_path = path.with_name(path.name + ".tmp")
        try:
            self._write_csv(temporary_path, rows, fields)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
