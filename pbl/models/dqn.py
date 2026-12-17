import os
import random
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.dqn_env import (
    ACTION_KEEP,
    ACTION_SWITCH,
    DIRECTIONS,
    MAX_GREEN_SECONDS,
    MAX_QUEUE,
    MAX_STARVATION_NORM,
    MAX_WAIT_NORM,
    MIN_GREEN_SECONDS,
    N_ACTIONS,
    YELLOW_SECONDS,
    selectJumpTarget,
)

DEFAULT_CHECKPOINT_PATH = (
    Path(__file__).resolve().parent.parent / "checkpoints" / "dqn.pt"
)


class QNetwork(nn.Module):
    def __init__(self, state_dim=13, n_actions=N_ACTIONS, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)

    def inspect(self, x):
        activations = []
        for layer in self.net:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                activations.append(x)
        return x, activations


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, duration=1):
        self.buf.append((state, action, reward, next_state, done, duration))

    def sample(self, batch_size):
        batch, _ = self.sample_with_indices(batch_size)
        s, a, r, ns, d, durations = batch
        return s, a, r, ns, d, durations

    def sample_with_indices(self, batch_size):
        indices = random.sample(range(len(self.buf)), batch_size)
        batch = [self.buf[index] for index in indices]
        s, a, r, ns, d, durations = zip(*batch)
        tensors = (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(np.array(ns), dtype=torch.float32),
            torch.tensor(d, dtype=torch.float32),
            torch.tensor(durations, dtype=torch.float32),
        )
        return tensors, indices

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(
        self,
        state_dim=13,
        n_actions=N_ACTIONS,
        lr=1e-3,
        gamma=0.95,
        eps_start=1.0,
        eps_end=0.01,
        eps_decay=0.992,
        batch_size=64,
        target_update=200,
        buffer_size=50_000,
        device=None,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.policy = QNetwork(state_dim, n_actions).to(self.device)
        self.target = QNetwork(state_dim, n_actions).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()

        self.opt = optim.Adam(self.policy.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(buffer_size)
        self.train_steps = 0
        self.last_update_diagnostics = None

    def act(self, state, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            s = (
                torch.tensor(state, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
            )
            return int(self.policy(s).argmax(dim=1).item())

    def update(self, state, action, reward, next_state, done, duration=1):
        if not isinstance(duration, (int, np.integer)) or duration <= 0:
            raise ValueError("duration must be a positive integer")
        self.last_update_diagnostics = None
        self.buffer.push(
            state, action, reward, next_state, float(done), int(duration)
        )
        if len(self.buffer) < self.batch_size:
            return None

        sampled, indices = self.buffer.sample_with_indices(self.batch_size)
        s, a, r, ns, d, durations = sampled
        s = s.to(self.device)
        a = a.to(self.device)
        r = r.to(self.device)
        ns = ns.to(self.device)
        d = d.to(self.device)
        durations = durations.to(self.device)

        q = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target(ns).max(dim=1).values
            discount = torch.pow(torch.full_like(durations, self.gamma), durations)
            target = r + discount * q_next * (1.0 - d)
        td_errors = (target - q).detach().abs().cpu().numpy()
        predictions = q.detach().cpu().numpy()
        targets = target.detach().cpu().numpy()
        sampled_transitions = list(self.buffer.buf)
        details = []
        for batch_index, buffer_index in enumerate(indices):
            transition = sampled_transitions[buffer_index]
            details.append(
                {
                    "buffer_age": len(sampled_transitions) - buffer_index,
                    "state": np.asarray(transition[0], dtype=np.float32).tolist(),
                    "action": int(transition[1]),
                    "reward": float(transition[2]),
                    "next_state": np.asarray(transition[3], dtype=np.float32).tolist(),
                    "done": bool(transition[4]),
                    "duration": int(transition[5]),
                    "q_prediction": float(predictions[batch_index]),
                    "q_target": float(targets[batch_index]),
                    "td_error": float(td_errors[batch_index]),
                }
            )

        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.opt.step()

        self.train_steps += 1
        if self.train_steps % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())

        self.last_update_diagnostics = {
            "loss": float(loss.item()),
            "gradient_norm": float(gradient_norm.item()),
            "sampled_td_errors": td_errors.tolist(),
            "sampled_transitions": details,
        }
        return float(loss.item())

    def inspect_state(self, state):
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values, activations = self.policy.inspect(state_tensor)
            target_values = self.target(state_tensor)
        return {
            "q_values": q_values[0].cpu().numpy().astype(float).tolist(),
            "target_q_values": target_values[0].cpu().numpy().astype(float).tolist(),
            "activations": [
                activation[0].cpu().numpy().astype(float).tolist()
                for activation in activations
            ],
        }

    def feature_sensitivity(self, state, action):
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            action_value = self.policy(state_tensor.unsqueeze(0))[0, action]
            gradient = torch.autograd.grad(action_value, state_tensor)[0]
        return gradient.detach().abs().cpu().numpy().astype(float).tolist()

    def parameter_diagnostics(self, initial_policy):
        policy_squared = 0.0
        drift_squared = 0.0
        gap_squared = 0.0
        target_parameters = dict(self.target.named_parameters())
        with torch.no_grad():
            for name, parameter in self.policy.named_parameters():
                policy_squared += float(torch.sum(parameter**2).item())
                drift_squared += float(
                    torch.sum((parameter - initial_policy[name].to(self.device)) ** 2)
                    .item()
                )
                gap_squared += float(
                    torch.sum((parameter - target_parameters[name]) ** 2).item()
                )
        return {
            "policy_weight_l2": float(np.sqrt(policy_squared)),
            "weight_drift_l2": float(np.sqrt(drift_squared)),
            "online_target_parameter_gap_l2": float(np.sqrt(gap_squared)),
        }

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def _checkpoint_config(self):
        return {
            "state_dim": self.policy.net[0].in_features,
            "n_actions": self.n_actions,
            "gamma": self.gamma,
            "eps_end": self.eps_end,
            "eps_decay": self.eps_decay,
            "batch_size": self.batch_size,
            "target_update": self.target_update,
            "buffer_size": self.buffer.buf.maxlen,
        }

    @staticmethod
    def _atomic_torch_save(payload, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(path.name + ".tmp")
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def save(self, path):
        self._atomic_torch_save(
            {"policy": self.policy.state_dict(), "eps": self.eps}, path
        )

    def load(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(data["policy"])
        self.target.load_state_dict(data["policy"])
        self.eps = data.get("eps", self.eps_end)

    def save_training_checkpoint(self, path, training_state):
        transitions = list(self.buffer.buf)
        if transitions:
            replay_buffer = {
                "states": torch.from_numpy(
                    np.stack([item[0] for item in transitions]).astype(np.float32)
                ),
                "actions": torch.tensor(
                    [item[1] for item in transitions], dtype=torch.long
                ),
                "rewards": torch.tensor(
                    [item[2] for item in transitions], dtype=torch.float32
                ),
                "next_states": torch.from_numpy(
                    np.stack([item[3] for item in transitions]).astype(np.float32)
                ),
                "dones": torch.tensor(
                    [item[4] for item in transitions], dtype=torch.float32
                ),
                "durations": torch.tensor(
                    [item[5] for item in transitions], dtype=torch.float32
                ),
            }
        else:
            replay_buffer = {
                "states": torch.empty((0, self.policy.net[0].in_features)),
                "actions": torch.empty(0, dtype=torch.long),
                "rewards": torch.empty(0),
                "next_states": torch.empty((0, self.policy.net[0].in_features)),
                "dones": torch.empty(0),
                "durations": torch.empty(0),
            }

        numpy_state = np.random.get_state()
        payload = {
            "format": "dqn_training_checkpoint_v2",
            "config": self._checkpoint_config(),
            "policy": self.policy.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.opt.state_dict(),
            "eps": self.eps,
            "train_steps": self.train_steps,
            "replay_buffer": replay_buffer,
            "training_state": training_state,
            "rng": {
                "python": random.getstate(),
                "numpy_algorithm": numpy_state[0],
                "numpy_keys": torch.from_numpy(
                    numpy_state[1].astype(np.int64)
                ),
                "numpy_position": numpy_state[2],
                "numpy_has_gauss": numpy_state[3],
                "numpy_cached_gaussian": numpy_state[4],
                "torch": torch.get_rng_state(),
            },
        }
        self._atomic_torch_save(payload, path)

    def load_training_checkpoint(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") not in (
            "dqn_training_checkpoint_v1",
            "dqn_training_checkpoint_v2",
        ):
            raise ValueError(f"Unsupported DQN training checkpoint: {path}")

        saved_config = data["config"]
        current_config = self._checkpoint_config()
        for key in ("state_dim", "n_actions"):
            if saved_config[key] != current_config[key]:
                raise ValueError(
                    f"Checkpoint {key} is {saved_config[key]}, "
                    f"but this agent uses {current_config[key]}."
                )

        self.policy.load_state_dict(data["policy"])
        self.target.load_state_dict(data["target"])
        self.opt.load_state_dict(data["optimizer"])
        self.gamma = saved_config["gamma"]
        self.eps_end = saved_config["eps_end"]
        self.eps_decay = saved_config["eps_decay"]
        self.batch_size = saved_config["batch_size"]
        self.target_update = saved_config["target_update"]
        self.eps = data["eps"]
        self.train_steps = data["train_steps"]

        replay = data["replay_buffer"]
        self.buffer = ReplayBuffer(saved_config["buffer_size"])
        if "durations" not in replay:
            if len(replay["actions"]):
                warnings.warn(
                    "Discarding replay data from a checkpoint without action "
                    "durations; resume will continue with an empty replay buffer.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            if len(replay["durations"]) != len(replay["actions"]):
                raise ValueError(
                    f"Replay durations do not match actions in checkpoint: {path}"
                )
            for index in range(len(replay["actions"])):
                self.buffer.push(
                    replay["states"][index].numpy().copy(),
                    int(replay["actions"][index]),
                    float(replay["rewards"][index]),
                    replay["next_states"][index].numpy().copy(),
                    float(replay["dones"][index]),
                    int(replay["durations"][index]),
                )

        rng = data["rng"]
        random.setstate(rng["python"])
        np.random.set_state(
            (
                rng["numpy_algorithm"],
                rng["numpy_keys"].numpy().astype(np.uint32),
                rng["numpy_position"],
                rng["numpy_has_gauss"],
                rng["numpy_cached_gaussian"],
            )
        )
        torch.set_rng_state(rng["torch"].cpu())
        return data["training_state"]


class DynamicDQNController:
    """Live Pygame signal controller backed by a trained DQNAgent."""

    isDynamicStepController = True

    def __init__(
        self,
        agent,
        minGreen=MIN_GREEN_SECONDS,
        maxGreen=MAX_GREEN_SECONDS,
        yellowSeconds=YELLOW_SECONDS,
    ):
        self.agent = agent
        self.minGreen = minGreen
        self.maxGreen = maxGreen
        self.yellowSeconds = yellowSeconds
        self.sinceLastGreen = np.zeros(len(DIRECTIONS), dtype=np.float32)

    def initialGreens(self):
        return {idx: 0 for idx in range(len(DIRECTIONS))}

    def recordSecond(self, arrivalsByDirection):
        return

    def onYellowSecond(self):
        self.sinceLastGreen += 1.0

    def onPhaseChanged(self, newPhase):
        self.sinceLastGreen[newPhase] = 0.0

    def _buildState(self, queueCounts, waitCounts, timeInGreen):
        queues = np.array(
            [float(queueCounts.get(d, 0)) for d in DIRECTIONS], dtype=np.float32
        )
        waits = np.array(
            [float(waitCounts.get(d, 0.0)) for d in DIRECTIONS], dtype=np.float32
        )
        qNorm = np.clip(queues / float(MAX_QUEUE), 0.0, 1.0)
        wNorm = np.clip(waits / MAX_WAIT_NORM, 0.0, 1.0)
        sNorm = np.clip(self.sinceLastGreen / MAX_STARVATION_NORM, 0.0, 1.0)
        gNorm = np.array(
            [min(float(timeInGreen) / float(self.maxGreen), 1.0)], dtype=np.float32
        )
        return queues, waits, np.concatenate([qNorm, wNorm, sNorm, gNorm]).astype(np.float32)

    def decideNextPhase(self, currentPhase, timeInGreen, queueCounts, waitCounts):
        for idx in range(len(DIRECTIONS)):
            if idx == currentPhase:
                self.sinceLastGreen[idx] = 0.0
            else:
                self.sinceLastGreen[idx] += 1.0

        if timeInGreen < self.minGreen:
            return None

        queues, waits, state = self._buildState(queueCounts, waitCounts, timeInGreen)
        if timeInGreen >= self.maxGreen:
            return selectJumpTarget(queues, waits, self.sinceLastGreen, currentPhase)

        action = self.agent.act(state, greedy=True)
        if action == ACTION_KEEP:
            return None
        if action == ACTION_SWITCH:
            return (currentPhase + 1) % len(DIRECTIONS)
        return selectJumpTarget(queues, waits, self.sinceLastGreen, currentPhase)


def runDQNSimulation(
    scenarioName, runDurationSeconds, checkpointPath=DEFAULT_CHECKPOINT_PATH
):
    """Run the intersection simulation with a trained Deep Q-Learning controller."""
    from models.fixed_cycle import runSimulation
    from screens.screens import showModelNotReady

    ckpt = Path(checkpointPath)
    if not ckpt.exists():
        print(
            f"[DQN] Checkpoint not found at {ckpt}. "
            "Run 'python train_dqn.py' first to train the model."
        )
        showModelNotReady(
            "Deep Q-Learning (train_dqn.py required)",
            scenarioName,
            runDurationSeconds,
        )
        return "launcher"

    agent = DQNAgent(state_dim=13, n_actions=N_ACTIONS)
    agent.load(ckpt)
    agent.eps = 0.0
    print(f"[DQN] Loaded trained checkpoint from {ckpt}")

    controller = DynamicDQNController(agent=agent)
    return runSimulation(
        scenarioName,
        runDurationSeconds,
        modelLabel="Deep Q-Learning",
        signalController=controller,
    )
