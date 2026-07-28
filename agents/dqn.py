"""Phase 5: Deep Q-Network (DQN). Uses the continuous state vector
encoder from Phase 2 (env/state_encoders.py::continuous_state_vector)
instead of the discretized tuples the tabular methods use -- a neural
network approximates Q(s,a) directly from the raw feature vector, so it
never needs a table indexed by exact state. That's precisely what the
tabular methods (Q-Learning/SARSA/Monte Carlo) lacked on international's
huge effective state space -- a network generalizes across similar
states instead of needing to visit each one individually.

Standard DQN stability mechanics: a target network, synced from the
online network every `target_update_freq` steps rather than every step
(so the bootstrap target doesn't chase a constantly-moving network), and
a replay buffer (breaks the correlation between consecutive on-policy
samples, so one gradient step draws from a shuffled mix of past
experience instead of whatever just happened). Both live entirely
inside update() -- called once per env.step() via BaseAgent's default
loop, exactly like Q-Learning -- so unlike SARSA/Monte Carlo/DP, this
agent needs no custom _run_episode.
"""

import random
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.base_agent import BaseAgent


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, seed: Optional[int] = None):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(BaseAgent):
    name = "dqn"
    MODEL_EXTENSION = ".pt"

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        replay_capacity: int = 50_000,
        batch_size: int = 64,
        min_replay_size: int = 1000,
        target_update_freq: int = 500,
        seed: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.min_replay_size = min_replay_size
        self.target_update_freq = target_update_freq
        self._explore = False
        self._step_count = 0

        torch.manual_seed(seed if seed is not None else 0)
        self.rng = np.random.default_rng(seed)

        self.q_network = QNetwork(state_dim, n_actions, hidden_dim)
        self.target_network = QNetwork(state_dim, n_actions, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        # Huber loss: standard DQN choice -- quadratic near zero but linear
        # for large errors, so a rare huge-magnitude reward (we've seen
        # rewards in the tens of thousands on international) doesn't blow
        # up the gradient the way squared error would.
        self.loss_fn = nn.SmoothL1Loss()

        self.replay_buffer = ReplayBuffer(replay_capacity, seed=seed)

    def on_episode_start(self, info=None) -> None:
        if self._explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def select_action(self, state, info=None) -> int:
        if self._explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():
            state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
            q_values = self.q_network(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)
        if len(self.replay_buffer) < self.min_replay_size:
            return  # warm up the buffer before the first gradient step

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states_t = torch.as_tensor(states)
        actions_t = torch.as_tensor(actions).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards)
        next_states_t = torch.as_tensor(next_states)
        dones_t = torch.as_tensor(dones)

        q_values = self.q_network(states_t).gather(1, actions_t).squeeze(1)
        with torch.no_grad():
            next_q_values = self.target_network(next_states_t).max(dim=1).values
            targets = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._step_count += 1
        if self._step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def train(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self._explore = True
        try:
            return super().train(env, episodes, seed=seed)
        finally:
            self._explore = False

    def evaluate(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self._explore = False
        return super().evaluate(env, episodes, seed=seed)

    def save(self, path) -> None:
        # The replay buffer isn't persisted -- it's only needed to keep
        # training, not to evaluate a fixed policy, and saving hundreds of
        # thousands of transitions for that would be a lot of dead weight.
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "agent_type": self.name,
            "params": {
                "state_dim": self.state_dim,
                "n_actions": self.n_actions,
                "hidden_dim": self.hidden_dim,
                "lr": self.lr,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
                "batch_size": self.batch_size,
                "min_replay_size": self.min_replay_size,
                "target_update_freq": self.target_update_freq,
            },
            "q_network_state_dict": self.q_network.state_dict(),
            "target_network_state_dict": self.target_network.state_dict(),
        }, path)

    def load(self, path) -> None:
        payload = torch.load(path, weights_only=False)
        params = payload["params"]
        self.state_dim = params["state_dim"]
        self.n_actions = params["n_actions"]
        self.hidden_dim = params["hidden_dim"]
        self.lr = params["lr"]
        self.gamma = params["gamma"]
        self.epsilon = params["epsilon"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        self.batch_size = params["batch_size"]
        self.min_replay_size = params["min_replay_size"]
        self.target_update_freq = params["target_update_freq"]

        self.q_network = QNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.q_network.load_state_dict(payload["q_network_state_dict"])
        self.target_network = QNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.target_network.load_state_dict(payload["target_network_state_dict"])
        self.target_network.eval()
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
