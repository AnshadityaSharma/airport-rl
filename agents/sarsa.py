"""Phase 4: tabular SARSA. Same discretized state encoder, same
epsilon-greedy exploration, same hyperparameter shape as Q-Learning
(agents/q_learning.py) so the two are directly comparable.

The only algorithmic difference is on-policy vs off-policy: SARSA's TD
target uses the Q-value of the action it will ACTUALLY take next (drawn
from the same epsilon-greedy policy it's learning), not the max over
next-state actions. That means the next action has to be chosen *before*
the update happens, which doesn't fit BaseAgent's default "select action,
step, then update" loop -- so this agent overrides _run_episode directly
rather than bolting an extra parameter onto update()'s shared signature
that every other agent would have to ignore.
"""

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from agents.base_agent import BaseAgent


class SarsaAgent(BaseAgent):
    name = "sarsa"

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
        self._explore = False

    def on_episode_start(self, info=None) -> None:
        if self._explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def select_action(self, state, info=None) -> int:
        if self._explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def _sarsa_update(self, state, action, reward, next_state, next_action, done) -> None:
        next_q = 0.0 if done else float(self.q_table[next_state][next_action])
        td_target = reward + self.gamma * next_q
        self.q_table[state][action] += self.alpha * (td_target - self.q_table[state][action])

    def train(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self._explore = True
        try:
            return [
                self._run_episode(env, learn=True, seed=s)
                for s in self._episode_seeds(episodes, seed)
            ]
        finally:
            self._explore = False

    def evaluate(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self._explore = False
        return [
            self._run_episode(env, learn=False, seed=s)
            for s in self._episode_seeds(episodes, seed)
        ]

    def _run_episode(self, env, learn: bool, seed: Optional[int] = None) -> dict:
        state, info = env.reset(seed=seed)
        self.on_episode_start(info)
        action = self.select_action(state, info)
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_action = None if done else self.select_action(next_state, info)
            if learn:
                self._sarsa_update(state, action, reward, next_state, next_action, done)
            state, action = next_state, next_action
            total_reward += reward
            steps += 1
        return {"total_reward": total_reward, "steps": steps, "final_info": info}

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
