"""Phase 4: tabular Q-Learning, using the discretized state encoder from
Phase 2 (env/state_encoders.py::discretize_state). The Q-table is a plain
dict keyed by that encoder's output tuple -- it doesn't need the nominal
state space to be small, only that whatever states actually get visited
recur often enough to learn from.
"""

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from agents.base_agent import BaseAgent


class QLearningAgent(BaseAgent):
    name = "q_learning"

    def __init__(
        self,
        max_lanes: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: Optional[int] = None,
    ):
        self.max_lanes = max_lanes
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table: dict = defaultdict(lambda: np.zeros(self.n_actions))
        self._explore = False  # off unless train() turns it on

    def on_episode_start(self, info=None) -> None:
        if self._explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def select_action(self, state, info=None) -> int:
        if self._explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        best_next = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.gamma * best_next
        self.q_table[state][action] += self.alpha * (td_target - self.q_table[state][action])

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
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": self.name,
            "params": {
                "max_lanes": self.max_lanes,
                "n_actions": self.n_actions,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            "q_table": dict(self.q_table),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        params = payload["params"]
        self.max_lanes = params["max_lanes"]
        self.n_actions = params["n_actions"]
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.epsilon = params["epsilon"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))
        self.q_table.update(payload["q_table"])
