import json
import math
from pathlib import Path

DIRECTIONS = ("right", "down", "left", "up")
SATURATION_FLOW_PATH = (
    Path(__file__).resolve().parent.parent / "json" / "saturation_flow.json"
)

MIN_GREEN_SECONDS = 7
MAX_GREEN_SECONDS = 45
YELLOW_SECONDS = 5
LOST_TIME_PER_PHASE = 4.0
MAX_CRITICAL_FLOW_RATIO = 0.90
MAX_CYCLE_SECONDS = 180.0
ARRIVAL_EMA_ALPHA = 0.35
QUEUE_PRESSURE_WEIGHT = 1.0


def loadSaturationFlow(saturationPath=SATURATION_FLOW_PATH):
    """Load and validate the calibrated saturation flow rate (veh/s)."""
    with Path(saturationPath).open(encoding="utf-8") as saturationFile:
        payload = json.load(saturationFile)

    value = payload.get("saturation_flow_vehicles_per_second")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"{saturationPath} must define a positive finite saturation_flow_vehicles_per_second"
        )
    return float(value)


def _allocateGreenTimes(availableGreen, flowRatios, minGreen, maxGreen):
    """Distribute available green across phases within [minGreen, maxGreen]."""
    numPhases = len(flowRatios)
    greens = [None] * numPhases
    remainingBudget = float(availableGreen)
    unfixed = list(range(numPhases))

    while unfixed:
        ratioSum = sum(flowRatios[idx] for idx in unfixed)
        if ratioSum <= 0:
            share = remainingBudget / len(unfixed)
            proposals = {idx: share for idx in unfixed}
        else:
            proposals = {
                idx: remainingBudget * (flowRatios[idx] / ratioSum)
                for idx in unfixed
            }

        clampedAny = False
        nextUnfixed = []
        for idx in unfixed:
            proposal = proposals[idx]
            if proposal < minGreen:
                greens[idx] = minGreen
                remainingBudget -= minGreen
                clampedAny = True
            elif proposal > maxGreen:
                greens[idx] = maxGreen
                remainingBudget -= maxGreen
                clampedAny = True
            else:
                nextUnfixed.append(idx)

        if not clampedAny:
            rounded = {
                idx: max(minGreen, min(maxGreen, round(proposals[idx])))
                for idx in unfixed
            }
            for idx, value in rounded.items():
                greens[idx] = value
            break

        unfixed = nextUnfixed

    return [int(value) for value in greens]


def computeWebsterTimings(
    arrivalRates,
    saturationFlow,
    queueCounts=None,
    minGreen=MIN_GREEN_SECONDS,
    maxGreen=MAX_GREEN_SECONDS,
    yellowSeconds=YELLOW_SECONDS,
    lostTimePerPhase=LOST_TIME_PER_PHASE,
    referenceCycleSeconds=40.0,
):
    """Compute Webster's optimal cycle length and per-phase green times."""
    if saturationFlow <= 0:
        raise ValueError("saturationFlow must be positive")

    numPhases = len(DIRECTIONS)
    flowRatios = []
    for direction in DIRECTIONS:
        baseRate = max(0.0, float(arrivalRates.get(direction, 0.0)))
        queueSize = (
            max(0, int(queueCounts.get(direction, 0)))
            if queueCounts is not None
            else 0
        )
        queuePressure = (
            QUEUE_PRESSURE_WEIGHT
            * (queueSize / max(float(referenceCycleSeconds), 30.0))
            if queueSize > 0
            else 0.0
        )
        flowRatios.append((baseRate + queuePressure) / saturationFlow)

    rawTotalFlowRatio = sum(flowRatios)
    criticalFlowRatio = min(rawTotalFlowRatio, MAX_CRITICAL_FLOW_RATIO)
    totalLostTime = numPhases * lostTimePerPhase
    optimalCycle = (1.5 * totalLostTime + 5.0) / (1.0 - criticalFlowRatio)

    totalYellow = numPhases * yellowSeconds
    minCycle = totalYellow + numPhases * minGreen
    maxCycle = min(MAX_CYCLE_SECONDS, totalYellow + numPhases * maxGreen)
    boundedCycle = max(minCycle, min(optimalCycle, maxCycle))
    availableGreen = max(numPhases * minGreen, boundedCycle - totalYellow)

    greenList = _allocateGreenTimes(availableGreen, flowRatios, minGreen, maxGreen)
    greensByIndex = {idx: greenList[idx] for idx in range(numPhases)}
    actualCycle = sum(greenList) + totalYellow
    return {
        "greens": greensByIndex,
        "cycle_seconds": actualCycle,
        "raw_optimal_cycle": optimalCycle,
        "critical_flow_ratio": rawTotalFlowRatio,
    }


class DynamicWebsterController:
    """Adapts Webster green splits every full 4-phase cycle from live traffic."""

    def __init__(
        self,
        baseArrivalRates,
        saturationFlow,
        minGreen=MIN_GREEN_SECONDS,
        maxGreen=MAX_GREEN_SECONDS,
        yellowSeconds=YELLOW_SECONDS,
        lostTimePerPhase=LOST_TIME_PER_PHASE,
        emaAlpha=ARRIVAL_EMA_ALPHA,
    ):
        self.baseArrivalRates = {
            direction: max(0.0, float(baseArrivalRates[direction]))
            for direction in DIRECTIONS
        }
        self.emaArrivalRates = dict(self.baseArrivalRates)
        self.saturationFlow = float(saturationFlow)
        self.minGreen = minGreen
        self.maxGreen = maxGreen
        self.yellowSeconds = yellowSeconds
        self.lostTimePerPhase = lostTimePerPhase
        self.emaAlpha = emaAlpha

        self.cycleCount = 0
        self.cycleElapsedSeconds = 0
        self.cycleArrivals = {direction: 0 for direction in DIRECTIONS}
        self.lastCycleDuration = 52.0
        self.currentGreens = {}
        self.lastResult = None

    def initialGreens(self):
        result = computeWebsterTimings(
            self.emaArrivalRates,
            self.saturationFlow,
            minGreen=self.minGreen,
            maxGreen=self.maxGreen,
            yellowSeconds=self.yellowSeconds,
            lostTimePerPhase=self.lostTimePerPhase,
            referenceCycleSeconds=self.lastCycleDuration,
        )
        self.currentGreens = dict(result["greens"])
        self.lastCycleDuration = float(result["cycle_seconds"])
        self.lastResult = result
        self._logCycleUpdate("init", result)
        return dict(self.currentGreens)

    def recordSecond(self, arrivalsByDirection):
        self.cycleElapsedSeconds += 1
        for direction in DIRECTIONS:
            self.cycleArrivals[direction] += int(arrivalsByDirection.get(direction, 0))

    def onCycleComplete(self, queueCounts):
        elapsed = max(1, self.cycleElapsedSeconds)
        for direction in DIRECTIONS:
            observedRate = self.cycleArrivals[direction] / elapsed
            self.emaArrivalRates[direction] = (
                (1.0 - self.emaAlpha) * self.emaArrivalRates[direction]
                + self.emaAlpha * observedRate
            )
            self.cycleArrivals[direction] = 0
        self.cycleElapsedSeconds = 0
        self.cycleCount += 1

        result = computeWebsterTimings(
            self.emaArrivalRates,
            self.saturationFlow,
            queueCounts=queueCounts,
            minGreen=self.minGreen,
            maxGreen=self.maxGreen,
            yellowSeconds=self.yellowSeconds,
            lostTimePerPhase=self.lostTimePerPhase,
            referenceCycleSeconds=self.lastCycleDuration,
        )
        self.currentGreens = dict(result["greens"])
        self.lastCycleDuration = float(result["cycle_seconds"])
        self.lastResult = result
        self._logCycleUpdate(f"cycle {self.cycleCount}", result, queueCounts)
        return dict(self.currentGreens)

    def _logCycleUpdate(self, tag, result, queueCounts=None):
        greenSummary = ", ".join(
            f"{direction}={result['greens'][idx]}s"
            for idx, direction in enumerate(DIRECTIONS)
        )
        queueInfo = (
            " | queues=("
            + ", ".join(f"{d}={queueCounts.get(d, 0)}" for d in DIRECTIONS)
            + ")"
            if queueCounts is not None
            else ""
        )
        print(
            f"[Webster {tag}] C={result['cycle_seconds']}s "
            f"(C0={result['raw_optimal_cycle']:.1f}s, Y={result['critical_flow_ratio']:.3f}) "
            f"| {greenSummary}{queueInfo}"
        )


def runWebsterSimulation(scenarioName, runDurationSeconds):
    """Run the intersection simulation with Dynamic Webster signal control."""
    from models.fixed_cycle import loadTrafficScenarios, runSimulation

    trafficScenario = loadTrafficScenarios()[scenarioName]
    saturationFlow = loadSaturationFlow()
    controller = DynamicWebsterController(
        baseArrivalRates=trafficScenario["arrivals_per_second"],
        saturationFlow=saturationFlow,
    )
    return runSimulation(
        scenarioName,
        runDurationSeconds,
        modelLabel="Webster Model",
        signalController=controller,
    )
