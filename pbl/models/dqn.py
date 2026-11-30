import random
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


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, *transition):
        self.buf.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(np.array(ns), dtype=torch.float32),
            torch.tensor(d, dtype=torch.float32),
        )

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
        eps_end=0.05,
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

    def act(self, state, greedy=False):
        if not greedy and random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            s = (
                torch.tensor(state, dtype=torch.float32, device=self.device)
                .unsqueeze(0)
            )
            return int(self.policy(s).argmax(dim=1).item())

    def update(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, float(done))
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        s = s.to(self.device)
        a = a.to(self.device)
        r = r.to(self.device)
        ns = ns.to(self.device)
        d = d.to(self.device)

        q = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target(ns).max(dim=1).values
            target = r + self.gamma * q_next * (1.0 - d)

        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 10.0)
        self.opt.step()

        self.train_steps += 1
        if self.train_steps % self.target_update == 0:
            self.target.load_state_dict(self.policy.state_dict())

        return float(loss.item())

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": self.policy.state_dict(), "eps": self.eps}, path)

    def load(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(data["policy"])
        self.target.load_state_dict(data["policy"])
        self.eps = data.get("eps", self.eps_end)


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
        return

    agent = DQNAgent(state_dim=13, n_actions=N_ACTIONS)
    agent.load(ckpt)
    agent.eps = 0.0
    print(f"[DQN] Loaded trained checkpoint from {ckpt}")

    controller = DynamicDQNController(agent=agent)
    runSimulation(
        scenarioName,
        runDurationSeconds,
        modelLabel="Deep Q-Learning",
        signalController=controller,
    )
