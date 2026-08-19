"""Phase 6: Dyna-Q planning-step comparison (exp_id 17). Same discretized
state encoder, alpha, gamma, and epsilon schedule as Q-Learning
(agents/q_learning.py) -- Dyna-Q with planning_steps=0 degenerates to
plain Q-Learning exactly, which is the built-in sanity check for this
implementation.

The only addition over Q-Learning: after every REAL environment step,
also record (state, action) -> (reward, next_state, done) in a tabular
model, then take `planning_steps` extra Q-learning-style updates purely
from that model, replaying previously-observed (state, action) pairs
without touching the environment. This is the classic Dyna-Q "sample
model" (Sutton & Barto, ch. 8): it predicts whatever outcome was most
recently observed for a given (state, action), treating the environment
as deterministic even though it isn't -- a standard, well-established
simplification for tabular Dyna-Q, not a deviation introduced here. More
planning steps per real step means more reuse of experience already
collected, which is the whole point of the comparison: does planning
let the agent reach the same Q-values with fewer real environment
interactions?

Different planning_steps values are compared by varying the config
LABEL passed to track_run (e.g. "domestic_planning5"), not by treating
each value as a different algorithm -- exactly the precedent
train_q_learning_extended.py already set (same agent.name="q_learning",
config="international_extended"). All variants here share
agent.name="dyna" and exp_id 17.
"""

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from agents.base_agent import BaseAgent


class DynaQAgent(BaseAgent):
    name = "dyna"

    def __init__(
        self,
        max_lanes: int,
        n_actions: int,
        planning_steps: int = 5,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: Optional[int] = None,
    ):
        self.max_lanes = max_lanes
        self.n_actions = n_actions
        self.planning_steps = planning_steps
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table: dict = defaultdict(lambda: np.zeros(self.n_actions))
        self.model: dict = {}  # (state, action) -> (reward, next_state, done) -- last observed outcome
        self.observed_pairs: list = []  # (state, action) pairs seen so far, sampled uniformly during planning
        self._observed_set: set = set()
        self._explore = False

    def on_episode_start(self, info=None) -> None:
        if self._explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def select_action(self, state, info=None) -> int:
        if self._explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def _q_update(self, state, action, reward, next_state, done) -> None:
        best_next = np.max(self.q_table[next_state])
        target = reward if done else reward + self.gamma * best_next
        self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        # 1. Direct RL: identical to plain Q-Learning's real-experience update.
        self._q_update(state, action, reward, next_state, done)

        # 2. Model learning: remember this outcome for later replay.
        key = (state, action)
        if key not in self._observed_set:
            self._observed_set.add(key)
            self.observed_pairs.append(key)
        self.model[key] = (reward, next_state, done)

        # 3. Planning: replay `planning_steps` previously-observed
        # transitions purely from the model, no new environment steps.
        for _ in range(self.planning_steps):
            if not self.observed_pairs:
                break
            s, a = self.observed_pairs[self.rng.integers(len(self.observed_pairs))]
            r, s2, d = self.model[(s, a)]
            self._q_update(s, a, r, s2, d)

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
                "planning_steps": self.planning_steps,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            "q_table": dict(self.q_table),
            "model": self.model,
            "observed_pairs": self.observed_pairs,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        params = payload["params"]
        self.max_lanes = params["max_lanes"]
        self.n_actions = params["n_actions"]
        self.planning_steps = params["planning_steps"]
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.epsilon = params["epsilon"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))
        self.q_table.update(payload["q_table"])
        self.model = payload["model"]
        self.observed_pairs = payload["observed_pairs"]
        self._observed_set = set(self.observed_pairs)
