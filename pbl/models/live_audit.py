import csv
import re
from datetime import datetime
from pathlib import Path

DEFAULT_AUDIT_DIR = (
    Path(__file__).resolve().parent.parent / "live_simulation_audit"
)

SUMMARY_HEADERS = (
    "run_number",
    "timestamp",
    "model",
    "scenario",
    "duration_seconds",
    "elapsed_seconds",
    "avg_arrivals_per_s",
    "avg_queue_vehicles",
    "avg_wait_seconds",
    "throughput_per_s",
    "total_vehicles_passed",
    "crossed_right",
    "crossed_down",
    "crossed_left",
    "crossed_up",
    "report_png",
    "report_txt",
)


def _slugify(value):
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return cleaned.strip("_") or "unknown"


def getNextRunNumber(auditDir=DEFAULT_AUDIT_DIR):
    """Return the next sequential 1-based run number in auditDir."""
    auditPath = Path(auditDir)
    if not auditPath.exists():
        return 1

    maxNumber = 0
    for entry in auditPath.iterdir():
        match = re.match(r"^(\d+)_", entry.name)
        if match:
            maxNumber = max(maxNumber, int(match.group(1)))

    summaryPath = auditPath / "summary.csv"
    if summaryPath.exists():
        with summaryPath.open(encoding="utf-8", newline="") as csvFile:
            for row in csv.DictReader(csvFile):
                try:
                    maxNumber = max(maxNumber, int(row["run_number"]))
                except (KeyError, TypeError, ValueError):
                    continue
    return maxNumber + 1


def buildReportPaths(modelLabel, scenarioLabel, runDurationSeconds, auditDir=DEFAULT_AUDIT_DIR):
    """Build sequential numbered PNG, TXT, and summary CSV paths for a run."""
    auditPath = Path(auditDir)
    auditPath.mkdir(parents=True, exist_ok=True)
    runNumber = getNextRunNumber(auditPath)
    baseName = (
        f"{runNumber}_{_slugify(modelLabel)}_{_slugify(scenarioLabel)}"
        f"_{int(runDurationSeconds)}s"
    )
    return (
        runNumber,
        auditPath / f"{baseName}.png",
        auditPath / f"{baseName}.txt",
        auditPath / "summary.csv",
    )


def saveLiveSimulationTextAndCsv(
    runNumber,
    txtPath,
    csvPath,
    pngPath,
    modelLabel,
    scenarioLabel,
    runDurationSeconds,
    metrics,
    liveStats,
    directionCounts,
):
    """Write a numbered human-readable TXT report and append a row to summary.csv."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed = int(liveStats.get("elapsed_seconds", 0))
    totalPassed = sum(int(directionCounts.get(d, 0)) for d in ("right", "down", "left", "up"))
    avgArrivals = liveStats["total_arrivals"] / elapsed if elapsed else 0.0
    avgQueue = (
        liveStats["queue_total"] / liveStats["queue_samples"]
        if liveStats.get("queue_samples")
        else 0.0
    )
    avgWait = (
        liveStats["completed_wait_seconds"] / liveStats["completed_wait_count"]
        if liveStats.get("completed_wait_count")
        else 0.0
    )
    throughput = totalPassed / elapsed if elapsed else 0.0

    lines = [
        f"=== Live Simulation Report #{runNumber} ===",
        f"Timestamp      : {timestamp}",
        f"Model          : {modelLabel}",
        f"Scenario       : {scenarioLabel} traffic",
        f"Target Duration: {runDurationSeconds} s",
        "",
        "--- Final Statistics ---",
    ]
    for label, value in metrics:
        lines.append(f"{label:<22}: {value}")

    lines.extend(["", "--- Direction-wise Summary ---"])
    samples = max(1, int(liveStats.get("queue_samples", 0)))
    for direction in ("right", "down", "left", "up"):
        crossed = int(directionCounts.get(direction, 0))
        dirAvgQueue = liveStats["queue_by_direction"].get(direction, 0) / samples
        waitCount = liveStats["wait_count_by_direction"].get(direction, 0)
        dirAvgWait = (
            liveStats["wait_by_direction"].get(direction, 0) / waitCount
            if waitCount
            else 0.0
        )
        lines.append(
            f"{direction:<6} | passed: {crossed:4d} | avg_queue: {dirAvgQueue:5.2f} | avg_wait: {dirAvgWait:5.1f} s"
        )

    Path(txtPath).write_text("\n".join(lines) + "\n", encoding="utf-8")

    csvFileExists = Path(csvPath).exists()
    with Path(csvPath).open("a", encoding="utf-8", newline="") as csvFile:
        writer = csv.DictWriter(csvFile, fieldnames=SUMMARY_HEADERS)
        if not csvFileExists:
            writer.writeheader()
        writer.writerow(
            {
                "run_number": runNumber,
                "timestamp": timestamp,
                "model": modelLabel,
                "scenario": scenarioLabel,
                "duration_seconds": int(runDurationSeconds),
                "elapsed_seconds": elapsed,
                "avg_arrivals_per_s": f"{avgArrivals:.2f}",
                "avg_queue_vehicles": f"{avgQueue:.2f}",
                "avg_wait_seconds": f"{avgWait:.1f}",
                "throughput_per_s": f"{throughput:.2f}",
                "total_vehicles_passed": totalPassed,
                "crossed_right": int(directionCounts.get("right", 0)),
                "crossed_down": int(directionCounts.get("down", 0)),
                "crossed_left": int(directionCounts.get("left", 0)),
                "crossed_up": int(directionCounts.get("up", 0)),
                "report_png": Path(pngPath).name,
                "report_txt": Path(txtPath).name,
            }
        )
