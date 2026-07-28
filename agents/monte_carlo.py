"""Phase 4: tabular Monte Carlo control (first-visit, on-policy). Same
discretized state encoder, same epsilon-greedy exploration schedule and
gamma as Q-Learning/SARSA, so all three are directly comparable.

The defining difference from both: MC has no bootstrapped per-step TD
update at all. It plays out a full episode under the current
epsilon-greedy policy, then walks the trajectory backwards computing
actual returns G_t, and updates each first-visited (state, action) pair
toward the sample-average of the returns that followed it -- no fixed
learning rate `alpha`, since the update is a running mean over N visits,
not a TD blend. That means there's nothing to update per env.step(); the
whole trajectory has to be buffered and the episode has to finish before
any learning happens. Like SARSA, that doesn't fit BaseAgent's default
select-then-step-then-update loop, so this agent overrides _run_episode
directly instead.
"""

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

from agents.base_agent import BaseAgent


class MonteCarloAgent(BaseAgent):
    name = "monte_carlo"

    def __init__(
        self,
        max_lanes: int,
        n_actions: int,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: Optional[int] = None,
    ):
        self.max_lanes = max_lanes
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_table: dict = defaultdict(lambda: np.zeros(self.n_actions))
        self.counts: dict = defaultdict(lambda: np.zeros(self.n_actions))
        self._explore = False

    def on_episode_start(self, info=None) -> None:
        if self._explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def select_action(self, state, info=None) -> int:
        if self._explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_table[state]))

    def _mc_update(self, trajectory: list[tuple]) -> None:
        # First-visit: find each (state, action) pair's earliest index up
        # front, so the backward return pass only updates on that index --
        # a later repeat of the same pair in this episode is skipped.
        first_occurrence = {}
        for idx, (state, action, _reward) in enumerate(trajectory):
            key = (state, action)
            if key not in first_occurrence:
                first_occurrence[key] = idx

        g = 0.0
        for t in range(len(trajectory) - 1, -1, -1):
            state, action, reward = trajectory[t]
            g = reward + self.gamma * g
            if first_occurrence[(state, action)] == t:
                self.counts[state][action] += 1
                n = self.counts[state][action]
                self.q_table[state][action] += (g - self.q_table[state][action]) / n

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
        trajectory = []
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            action = self.select_action(state, info)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            trajectory.append((state, action, reward))
            state = next_state
            total_reward += reward
            steps += 1
        if learn:
            self._mc_update(trajectory)
        return {"total_reward": total_reward, "steps": steps, "final_info": info}

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": self.name,
            "params": {
                "max_lanes": self.max_lanes,
                "n_actions": self.n_actions,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            "q_table": dict(self.q_table),
            "counts": dict(self.counts),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        params = payload["params"]
        self.max_lanes = params["max_lanes"]
        self.n_actions = params["n_actions"]
        self.gamma = params["gamma"]
        self.epsilon = params["epsilon"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions))
        self.q_table.update(payload["q_table"])
        self.counts = defaultdict(lambda: np.zeros(self.n_actions))
        self.counts.update(payload.get("counts", {}))
