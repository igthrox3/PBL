import argparse
import csv
import heapq
import math
from pathlib import Path
import re

import numpy as np


SCENARIO_COLORS = {
    "low": "tab:blue",
    "medium": "tab:orange",
    "high": "tab:green",
}
EVALUATION_SCENARIO = re.compile(r"^===\s+(.+?) traffic")
EVALUATION_ROW = re.compile(
    r"^\s*(C-Fixed|DQN|Webster)\s+"
    r"(-?\d+(?:\.\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?)\s*$"
)
EVALUATION_FIELDS = (
    "reward",
    "avg_queue",
    "max_queue",
    "avg_wait",
    "throughput",
)
METRIC_FIELDS = (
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
TREND_METRICS = (
    ("avg_queue", "average queue", False),
    ("avg_wait", "average wait", False),
    ("reward", "reward", True),
    ("throughput", "throughput", True),
    ("mean_sampled_td_error", "mean sampled TD error", False),
)


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def read_episode_metrics(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Episode metrics CSV not found: {path}")

    rows = []
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"episode", "scenario"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{path} has no episode/scenario columns")
        for raw in reader:
            row = {
                field: _number(raw.get(field))
                for field in METRIC_FIELDS
                if field not in ("episode", "scenario")
            }
            row["episode"] = int(raw["episode"])
            row["scenario"] = raw["scenario"]
            rows.append(row)
    if not rows:
        raise ValueError(f"No episode rows found in {path}")
    return rows


def read_evaluation_report(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {path}")

    results = {}
    current_scenario = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            scenario_match = EVALUATION_SCENARIO.match(line)
            if scenario_match:
                current_scenario = scenario_match.group(1).strip().lower()
                results[current_scenario] = {}
                continue
            row_match = EVALUATION_ROW.match(line)
            if row_match and current_scenario:
                model_name = row_match.group(1)
                results[current_scenario][model_name] = {
                    field: float(value)
                    for field, value in zip(
                        EVALUATION_FIELDS, row_match.groups()[1:]
                    )
                }
    if not results or not any("DQN" in models for models in results.values()):
        raise ValueError(
            f"No supported evaluation tables found in {path}. "
            "Expected the text output from evaluate.py."
        )
    return results


def _mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return float(np.mean(values)) if values else None


def _format(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _trend(rows, field, window, higher_is_better):
    values = [row[field] for row in rows if row.get(field) is not None]
    if len(values) < 2:
        return None
    width = min(window, len(values) // 2)
    if width == 0:
        return None
    previous = float(np.mean(values[-2 * width : -width]))
    recent = float(np.mean(values[-width:]))
    difference = recent - previous
    scale = abs(previous)
    change_pct = difference / scale * 100.0 if scale > 1e-12 else None
    if abs(difference) <= max(scale * 0.03, 1e-9):
        label = "no clear change"
    else:
        improved = difference > 0 if higher_is_better else difference < 0
        label = "improving" if improved else "worsening"
    return {
        "previous": previous,
        "recent": recent,
        "change_pct": change_pct,
        "label": label,
        "window": width,
    }


def _scenario_diagnostics(rows, window):
    ordered = sorted(rows, key=lambda row: row["episode"])
    report = {
        "episodes": len(ordered),
        "first_episode": ordered[0]["episode"],
        "last_episode": ordered[-1]["episode"],
        "trends": {},
        "flags": [],
    }
    for field, label, higher_is_better in TREND_METRICS:
        trend = _trend(ordered, field, window, higher_is_better)
        if trend is not None:
            report["trends"][field] = trend
            if trend["label"] == "worsening":
                report["flags"].append(
                    f"{label} worsened over the last {trend['window']} "
                    f"episodes ({_format(trend['previous'])} -> "
                    f"{_format(trend['recent'])})."
                )

    latest = ordered[-min(window, len(ordered)) :]
    for field in (
        "hidden_layer_0_dormant_neuron_ratio",
        "hidden_layer_1_dormant_neuron_ratio",
    ):
        value = _mean(latest, field)
        if value is not None and value >= 0.5:
            report["flags"].append(
                f"{field} averages {_format(value * 100, 1)}% in the latest "
                f"{len(latest)} episodes; inspect activation patterns before "
                "calling neurons permanently dead."
            )

    action_fields = (
        "replay_action_keep_fraction",
        "replay_action_switch_fraction",
        "replay_action_jump_fraction",
    )
    action_means = {field: _mean(latest, field) for field in action_fields}
    available = [value for value in action_means.values() if value is not None]
    if len(available) >= 2 and min(available) < 0.08:
        action_summary = ", ".join(
            "{}={}".format(
                key.replace("replay_action_", "").replace("_fraction", ""),
                _format(value * 100, 1) + "%",
            )
            for key, value in action_means.items()
            if value is not None
        )
        report["flags"].append(
            "Replay action distribution is skewed: at least one action is "
            f"below 8% on average in the latest window ({action_summary})."
        )
    report["latest_replay_action_fractions"] = action_means
    report["latest_weight_drift_l2"] = _mean(latest, "weight_drift_l2")
    report["latest_online_target_gap_l2"] = _mean(
        latest, "online_target_parameter_gap_l2"
    )
    report["latest_mean_sampled_td_error"] = _mean(
        latest, "mean_sampled_td_error"
    )
    report["latest_max_sampled_td_error"] = max(
        (
            row["max_sampled_td_error"]
            for row in latest
            if row["max_sampled_td_error"] is not None
        ),
        default=None,
    )
    return report, ordered


def _evaluation_findings(results):
    findings = []
    for scenario, models in results.items():
        dqn = models.get("DQN")
        if not dqn:
            continue
        for baseline in ("C-Fixed", "Webster"):
            comparison = models.get(baseline)
            if not comparison:
                continue
            queue_change = (
                (dqn["avg_queue"] - comparison["avg_queue"])
                / max(abs(comparison["avg_queue"]), 1e-9)
                * 100
            )
            wait_change = (
                (dqn["avg_wait"] - comparison["avg_wait"])
                / max(abs(comparison["avg_wait"]), 1e-9)
                * 100
            )
            throughput_change = (
                (dqn["throughput"] - comparison["throughput"])
                / max(abs(comparison["throughput"]), 1e-9)
                * 100
            )
            underperforming = []
            if queue_change > 3:
                underperforming.append(f"queue ({queue_change:+.1f}%)")
            if wait_change > 3:
                underperforming.append(f"wait ({wait_change:+.1f}%)")
            if underperforming:
                findings.append(
                    f"{scenario.title()}: DQN has higher "
                    f"{' and '.join(underperforming)} than {baseline}. "
                    "Prioritize this traffic regime for policy diagnostics."
                )
            else:
                findings.append(
                    f"{scenario.title()}: DQN queue {queue_change:+.1f}%, "
                    f"wait {wait_change:+.1f}%, throughput "
                    f"{throughput_change:+.1f}% versus {baseline}."
                )
    return findings


def _rolling(values, width):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return values
    width = min(width, len(values))
    kernel = np.ones(width, dtype=float) / width
    return np.convolve(values, kernel, mode="valid")


def _write_plot(rows_by_scenario, output_path, window):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 2, figsize=(15, 12))
    charts = (
        ("avg_queue", "Average queue (lower is better)"),
        ("reward", "Episode reward (higher is better)"),
        ("avg_wait", "Average wait (lower is better)"),
        ("mean_sampled_td_error", "Mean sampled TD error"),
        ("replay_action_keep_fraction", "Replay action fractions"),
        ("hidden_layer_0_dormant_neuron_ratio", "Dormant-neuron ratio"),
    )
    for axis, (field, title) in zip(axes.flat, charts):
        for scenario, rows in rows_by_scenario.items():
            available = [
                row for row in rows if row.get(field) is not None
            ]
            if not available:
                continue
            x = np.asarray([row["episode"] for row in available], dtype=int)
            y = np.asarray([row[field] for row in available], dtype=float)
            color = SCENARIO_COLORS.get(scenario)
            if field == "replay_action_keep_fraction":
                for action_field, action in (
                    ("replay_action_keep_fraction", "keep"),
                    ("replay_action_switch_fraction", "switch"),
                    ("replay_action_jump_fraction", "jump"),
                ):
                    action_rows = [
                        row for row in rows if row.get(action_field) is not None
                    ]
                    if action_rows:
                        action_values = np.asarray(
                            [row[action_field] for row in action_rows],
                            dtype=float,
                        )
                        smooth = _rolling(action_values, window)
                        action_x = np.asarray(
                            [row["episode"] for row in action_rows], dtype=int
                        )[len(action_values) - len(smooth) :]
                        axis.plot(
                            action_x,
                            smooth,
                            label=f"{scenario} {action}",
                            color=color,
                            linestyle={"keep": "-", "switch": "--", "jump": ":"}[
                                action
                            ],
                            alpha=0.85,
                        )
                continue
            smooth = _rolling(y, window)
            smooth_x = x[len(y) - len(smooth) :]
            axis.plot(
                x,
                y,
                color=color,
                alpha=0.12,
                linewidth=0.5,
            )
            axis.plot(
                smooth_x,
                smooth,
                color=color,
                label=scenario,
                linewidth=1.5,
            )
        axis.set_title(title)
        axis.set_xlabel("episode")
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend()
    figure.suptitle(f"DQN audit diagnostics (rolling window: {window})")
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)
    return output_path


def analyze_audit(audit_dir, output_dir=None, window=500, evaluation_path=None):
    audit_dir = Path(audit_dir)
    if window <= 0:
        raise ValueError("window must be greater than zero")
    rows = read_episode_metrics(audit_dir / "episode_metrics.csv")
    scenarios = {}
    rows_by_scenario = {}
    for scenario in sorted({row["scenario"] for row in rows}):
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        diagnostics, ordered = _scenario_diagnostics(scenario_rows, window)
        scenarios[scenario] = diagnostics
        rows_by_scenario[scenario] = ordered

    output_dir = Path(output_dir) if output_dir else audit_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = _write_plot(
        rows_by_scenario, output_dir / "training_diagnostics.png", window
    )

    worst_path = audit_dir / "top_worst_transitions.csv"
    worst_transitions = []
    if worst_path.is_file():
        with worst_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            worst_transitions = heapq.nlargest(
                10,
                reader,
                key=lambda row: abs(_number(row.get("td_error")) or 0.0),
            )

    evaluation_findings = []
    if evaluation_path:
        evaluation_findings = _evaluation_findings(
            read_evaluation_report(evaluation_path)
        )
    report_path = output_dir / "analysis_report.md"
    _write_report(
        report_path,
        audit_dir,
        scenarios,
        window,
        worst_transitions,
        evaluation_findings,
        evaluation_path,
        plot_path.name,
    )
    print(f"Audit episodes analyzed: {len(rows)}")
    print(f"Analysis report -> {report_path}")
    print(f"Diagnostic plot -> {plot_path}")
    return report_path


def _write_report(
    report_path,
    audit_dir,
    scenarios,
    window,
    worst_transitions,
    evaluation_findings,
    evaluation_path,
    plot_name,
):
    lines = [
        "# DQN audit analysis",
        "",
        f"- Audit: `{audit_dir}`",
        f"- Trend window: up to {window} episodes per scenario, comparing the latest window with the preceding window.",
        f"- Plot: [{plot_name}]({plot_name})",
        "",
        "These checks are diagnostic signals, not proof of cause. Scenario rates are randomized within each configured traffic level; confirm suspected issues across repeated deterministic evaluation runs before changing training.",
        "",
        "## Learning trends by scenario",
        "",
        "| Scenario | Episodes | Latest episode | Queue trend | Wait trend | Reward trend | TD-error trend |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    for scenario, data in scenarios.items():
        trends = data["trends"]
        cells = []
        for field in ("avg_queue", "avg_wait", "reward", "mean_sampled_td_error"):
            trend = trends.get(field)
            if not trend:
                cells.append("insufficient data")
                continue
            percent = (
                f", {trend['change_pct']:+.1f}%"
                if trend["change_pct"] is not None
                else ""
            )
            cells.append(
                f"{trend['label']}: {_format(trend['previous'])} -> "
                f"{_format(trend['recent'])}{percent}"
            )
        lines.append(
            f"| {scenario} | {data['episodes']} | {data['last_episode']} | "
            + " | ".join(cells)
            + " |"
        )
    lines.extend(["", "## Flags to investigate", ""])
    flags = [
        (scenario, flag)
        for scenario, data in scenarios.items()
        for flag in data["flags"]
    ]
    if flags:
        lines.extend(f"- **{scenario}:** {flag}" for scenario, flag in flags)
    else:
        lines.append(
            "No configured trend or replay/dormancy thresholds were crossed in the selected window."
        )
    lines.extend(
        [
            "",
            "## Latest network and replay diagnostics",
            "",
            "| Scenario | Mean sampled TD error | Highest episode max TD error | Weight drift L2 | Online-target gap L2 | Replay keep/switch/jump |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for scenario, data in scenarios.items():
        fractions = data["latest_replay_action_fractions"]
        lines.append(
            f"| {scenario} | {_format(data['latest_mean_sampled_td_error'])} | "
            f"{_format(data['latest_max_sampled_td_error'])} | "
            f"{_format(data['latest_weight_drift_l2'])} | "
            f"{_format(data['latest_online_target_gap_l2'])} | "
            f"{_format(fractions['replay_action_keep_fraction'], 3)} / "
            f"{_format(fractions['replay_action_switch_fraction'], 3)} / "
            f"{_format(fractions['replay_action_jump_fraction'], 3)} |"
        )
    lines.extend(["", "## Highest sampled TD-error transitions", ""])
    if worst_transitions:
        lines.extend(
            [
                "| Episode | Action | Absolute TD error | Buffer age | Reward |",
                "| ---: | --- | ---: | ---: | ---: |",
            ]
        )
        for row in worst_transitions:
            lines.append(
                f"| {row.get('episode', '')} | {row.get('action_name', '')} | "
                f"{_format(_number(row.get('td_error')))} | "
                f"{row.get('buffer_age_transitions', '')} | "
                f"{_format(_number(row.get('reward')))} |"
            )
    else:
        lines.append("No worst-transition CSV was available.")

    lines.extend(["", "## Evaluation comparison", ""])
    if evaluation_path:
        lines.append(f"Parsed summary: `{evaluation_path}`")
        lines.extend(f"- {finding}" for finding in evaluation_findings)
        lines.append(
            "Evaluation input contains means only; episode-level uncertainty and significance cannot be assessed from that text report."
        )
    else:
        lines.append(
            "No evaluation report supplied. Pass `--evaluation path/to/evaluation.txt` to compare DQN with C-Fixed and Webster."
        )
    lines.extend(
        [
            "",
            "## Suggested investigation order",
            "",
            "1. Check whether queue/wait trends worsen in one traffic regime or across all regimes.",
            "2. For affected episodes, inspect the matching `steps/episode_NNNNNN.csv` and `seconds/episode_NNNNNN.csv` files around the change.",
            "3. Compare TD errors, dormant ratios, target gap, replay action balance, and the worst-transition table; treat correlations as clues, not causes.",
            "4. Re-run evaluation with more episodes and compare the DQN against both baselines before adjusting hyperparameters.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Summarize DQN audit trends and likely training trouble signals"
    )
    parser.add_argument(
        "--audit",
        type=Path,
        required=True,
        help="audit run directory containing episode_metrics.csv",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        help="optional text report produced by evaluate.py",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=500,
        help="per-scenario episodes per comparison window and plot smoother",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="analysis output directory (default: AUDIT/analysis)",
    )
    arguments = parser.parse_args()
    analyze_audit(
        arguments.audit,
        output_dir=arguments.output,
        window=arguments.window,
        evaluation_path=arguments.evaluation,
    )
