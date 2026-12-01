import json
from pathlib import Path

import numpy as np

DIRECTIONS = ("right", "down", "left", "up")
SCENARIOS_PATH = (
    Path(__file__).resolve().parent.parent / "json" / "traffic_scenarios.json"
)
SATURATION_FLOW_PATH = (
    Path(__file__).resolve().parent.parent / "json" / "saturation_flow.json"
)

ACTION_KEEP = 0
ACTION_SWITCH = 1
ACTION_JUMP = 2
N_ACTIONS = 3

MIN_GREEN_SECONDS = 7
MAX_GREEN_SECONDS = 45
YELLOW_SECONDS = 5
MAX_QUEUE = 40
MAX_WAIT_NORM = 120.0
MAX_STARVATION_NORM = 120.0
LOW_MEDIUM_WAITING_COST = 0.25
LOW_MEDIUM_THROUGHPUT_REWARD = 0.25
LOW_MEDIUM_REWARD_WEIGHT = 1.25


def loadScenarioArrivalRates(scenariosPath=SCENARIOS_PATH):
    with Path(scenariosPath).open(encoding="utf-8") as f:
        data = json.load(f)
    return {
        name: np.array(
            [float(sc["arrivals_per_second"][d]) for d in DIRECTIONS],
            dtype=np.float32,
        )
        for name, sc in data.items()
    }


def loadSaturationFlowRate(saturationPath=SATURATION_FLOW_PATH):
    with Path(saturationPath).open(encoding="utf-8") as f:
        data = json.load(f)
    return float(data["saturation_flow_vehicles_per_second"])


def computeUrgencyScores(queues, waits, sinceLastGreen, currentPhase):
    """Return urgency scores per direction; currentPhase gets -inf so JUMP picks another road."""
    scores = np.full(len(DIRECTIONS), -np.inf, dtype=np.float32)
    for idx in range(len(DIRECTIONS)):
        if idx == currentPhase:
            continue
        qNorm = min(float(queues[idx]) / MAX_QUEUE, 1.0)
        wNorm = min(float(waits[idx]) / MAX_WAIT_NORM, 1.0)
        sNorm = min(float(sinceLastGreen[idx]) / MAX_STARVATION_NORM, 1.0)
        scores[idx] = 0.5 * qNorm + 0.3 * wNorm + 0.2 * sNorm
    return scores


def selectJumpTarget(queues, waits, sinceLastGreen, currentPhase):
    scores = computeUrgencyScores(queues, waits, sinceLastGreen, currentPhase)
    return int(np.argmax(scores))


class TrafficEnvPBL:
    """Headless 4-phase traffic environment calibrated to pbl/json configs.

    Only returns states where the agent can actually act (yellow_remaining == 0
    and time_in_green >= min_green), eliminating ignored-action transitions.
    """

    def __init__(
        self,
        max_steps=500,
        arrival_rates=None,
        saturation_flow=None,
        min_green=MIN_GREEN_SECONDS,
        max_green=MAX_GREEN_SECONDS,
        yellow_time=YELLOW_SECONDS,
        max_queue=MAX_QUEUE,
        seed=None,
    ):
        self.max_steps = max_steps
        self.fixed_arrival_rates = (
            np.array(arrival_rates, dtype=np.float32)
            if arrival_rates is not None
            else None
        )
        self.scenario_rates = loadScenarioArrivalRates()
        self.saturation_flow = (
            float(saturation_flow)
            if saturation_flow is not None
            else loadSaturationFlowRate()
        )
        self.min_green = min_green
        self.max_green = max_green
        self.yellow_time = yellow_time
        self.max_queue = max_queue
        self.rng = np.random.default_rng(seed)

        self.state_dim = 13
        self.n_actions = N_ACTIONS
        self.reset(seed=seed)

    def _sampleEpisodeArrivalRates(self, scenario_name=None):
        if self.fixed_arrival_rates is not None:
            if scenario_name is not None:
                raise ValueError(
                    "scenario_name cannot be set with fixed arrival rates"
                )
            self.scenario_name = "custom"
            return self.fixed_arrival_rates.copy()
        if scenario_name is None:
            scenario_name = str(self.rng.choice(list(self.scenario_rates.keys())))
        elif scenario_name not in self.scenario_rates:
            raise ValueError(f"Unknown traffic scenario: {scenario_name}")
        self.scenario_name = scenario_name
        base = self.scenario_rates[scenario_name]
        jitter = self.rng.uniform(0.8, 1.2, size=len(DIRECTIONS)).astype(np.float32)
        return np.maximum(0.01, base * jitter)

    def reset(self, seed=None, scenario_name=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.arrival_rates = self._sampleEpisodeArrivalRates(scenario_name)
        self.queues = np.zeros(len(DIRECTIONS), dtype=np.int32)
        self.waiting = np.zeros(len(DIRECTIONS), dtype=np.float32)
        self.since_last_green = np.zeros(len(DIRECTIONS), dtype=np.float32)
        self.phase = 0
        self.time_in_green = 0
        self.step_count = 0
        self.cars_passed = 0
        self.max_queue_seen = 0
        self.history = {
            "queue": [],
            "wait": [],
            "throughput": [],
            "reward": [],
            "queues_by_direction": [],
            "waits_by_direction": [],
            "since_last_green": [],
            "time_in_green": [],
            "phase": [],
        }

        # Advance initial min_green locked seconds so reset() starts at a real decision point.
        for _ in range(self.min_green):
            if self.step_count >= self.max_steps:
                break
            self._simulateOneSecond(is_yellow=False)
            self.time_in_green += 1

        return self._getState()

    def _getState(self):
        qNorm = np.clip(self.queues / float(self.max_queue), 0.0, 1.0)
        wNorm = np.clip(self.waiting / MAX_WAIT_NORM, 0.0, 1.0)
        sNorm = np.clip(self.since_last_green / MAX_STARVATION_NORM, 0.0, 1.0)
        gNorm = np.array(
            [min(self.time_in_green / float(self.max_green), 1.0)],
            dtype=np.float32,
        )
        return np.concatenate([qNorm, wNorm, sNorm, gNorm]).astype(np.float32)

    def _simulateOneSecond(self, is_yellow):
        arrivals = self.rng.poisson(self.arrival_rates)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue)

        passed = 0
        if not is_yellow and self.queues[self.phase] > 0:
            # Probabilistic rounding around fractional saturation_flow (e.g. 2.45 veh/s)
            base_cap = int(self.saturation_flow)
            frac = self.saturation_flow - base_cap
            cap = base_cap + (1 if self.rng.random() < frac else 0)
            leaving = min(int(self.queues[self.phase]), cap)
            self.queues[self.phase] -= leaving
            passed = leaving

        self.waiting = np.where(self.queues > 0, self.waiting + 1.0, 0.0)
        for idx in range(len(DIRECTIONS)):
            if idx == self.phase and not is_yellow:
                self.since_last_green[idx] = 0.0
            else:
                self.since_last_green[idx] += 1.0

        self.cars_passed += passed
        self.step_count += 1

        step_max_q = int(np.max(self.queues))
        self.max_queue_seen = max(self.max_queue_seen, step_max_q)
        self.history["queue"].append(int(np.sum(self.queues)))
        self.history["wait"].append(float(np.sum(self.waiting)))
        self.history["throughput"].append(passed)
        self.history["queues_by_direction"].append(self.queues.copy())
        self.history["waits_by_direction"].append(self.waiting.copy())
        self.history["since_last_green"].append(self.since_last_green.copy())
        self.history["time_in_green"].append(int(self.time_in_green))
        self.history["phase"].append(int(self.phase))

        reward = self._computeStepReward(passed)
        self.history["reward"].append(reward)
        return reward

    def _computeStepReward(self, passed):
        if self.scenario_name in ("low", "medium"):
            reward = (
                -float(np.sum(self.queues))
                - LOW_MEDIUM_WAITING_COST * float(np.sum(self.waiting))
                + LOW_MEDIUM_THROUGHPUT_REWARD * passed
            )
            return LOW_MEDIUM_REWARD_WEIGHT * reward

        return -float(np.sum(self.queues)) - 0.1 * float(np.sum(self.waiting))

    def step(self, action):
        # Enforce max_green starvation guard
        if action == ACTION_KEEP and self.time_in_green >= self.max_green:
            action = ACTION_JUMP
        applied_action = action

        starting_step = self.step_count
        reward_sequence = []
        target_phase = self.phase
        if action == ACTION_KEEP:
            reward_sequence.append(self._simulateOneSecond(is_yellow=False))
            self.time_in_green += 1
        else:
            if action == ACTION_SWITCH:
                target_phase = (self.phase + 1) % len(DIRECTIONS)
            else:
                target_phase = selectJumpTarget(
                    self.queues, self.waiting, self.since_last_green, self.phase
                )

            for _ in range(self.yellow_time):
                if self.step_count >= self.max_steps:
                    break
                step_reward = self._simulateOneSecond(is_yellow=True)
                if not reward_sequence:
                    step_reward -= 0.5
                reward_sequence.append(step_reward)

            self.phase = target_phase
            self.time_in_green = 0
            for _ in range(self.min_green):
                if self.step_count >= self.max_steps:
                    break
                step_reward = self._simulateOneSecond(is_yellow=False)
                if not reward_sequence:
                    step_reward -= 0.5
                reward_sequence.append(step_reward)
                self.time_in_green += 1

        done = self.step_count >= self.max_steps
        step_trace = []
        for offset, step_reward in enumerate(reward_sequence):
            history_index = starting_step + offset
            step_trace.append(
                {
                    "sim_second": history_index + 1,
                    "phase": self.history["phase"][history_index],
                    "queues": self.history["queues_by_direction"][
                        history_index
                    ].copy(),
                    "waiting": self.history["waits_by_direction"][
                        history_index
                    ].copy(),
                    "since_last_green": self.history["since_last_green"][
                        history_index
                    ].copy(),
                    "time_in_green": self.history["time_in_green"][history_index],
                    "throughput": self.history["throughput"][history_index],
                    "reward": step_reward,
                }
            )
        info = {
            "queues": self.queues.copy(),
            "waiting": self.waiting.copy(),
            "phase": self.phase,
            "cars_passed": self.cars_passed,
            "applied_action": applied_action,
            "target_phase": target_phase,
            "step_trace": step_trace,
            "duration": self.step_count - starting_step,
            "reward_sequence": reward_sequence,
        }
        return self._getState(), float(sum(reward_sequence)), done, info

    def metrics(self):
        return {
            "avg_queue": (
                float(np.mean(self.history["queue"])) if self.history["queue"] else 0.0
            ),
            "avg_wait_per_step": (
                float(np.mean(self.history["wait"])) if self.history["wait"] else 0.0
            ),
            "total_throughput": int(self.cars_passed),
            "max_queue": int(self.max_queue_seen),
        }
