"""Common interface every algorithm -- this heuristic baseline through
tabular Q-learning through PPO/DDPG -- implements, so runner/train.py,
evaluate.py, and compare.py (Phase 8) can drive any of them identically
without knowing which algorithm is underneath.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class BaseAgent(ABC):
    name: str = "base_agent"
    # File extension save()/load() use for this agent's persisted model --
    # lets shared tracking code (runner/experiment_tracking.py) build a
    # correct model path for any agent without knowing its serialization
    # format. Override per-agent if it isn't pickle (e.g. plain JSON).
    MODEL_EXTENSION: str = ".pkl"

    @abstractmethod
    def select_action(self, state: Any, info: Optional[dict] = None) -> int:
        """`state` is whatever AirportSecurityEnv.reset()/step() returned
        (a discretized tuple or a continuous vector, depending on obs_type).
        `info` is the same-step info dict, which carries info['raw_state']
        -- the un-normalized values (actual queue counts, sim clock, etc).
        Most learning agents only need `state`; rule-based agents that key
        off real counts rather than normalized/binned features use `info`
        instead. Must return a valid action index for env.action_space.
        """
        raise NotImplementedError

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        """Called after every env.step() so learning agents can update from
        the transition. No-op by default -- agents with nothing to learn
        (like the heuristic baseline) simply don't override it.
        """
        pass

    def on_episode_start(self, info: Optional[dict] = None) -> None:
        """Optional hook for agents that carry per-episode state (e.g. the
        heuristic's idle-lane timers) to reset it. No-op by default.
        """
        pass

    def train(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        return [
            self._run_episode(env, learn=True, seed=s)
            for s in self._episode_seeds(episodes, seed)
        ]

    def evaluate(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        return [
            self._run_episode(env, learn=False, seed=s)
            for s in self._episode_seeds(episodes, seed)
        ]

    @staticmethod
    def _episode_seeds(episodes: int, seed: Optional[int]) -> list[Optional[int]]:
        # `seed=None` here means "no reproducibility requested" -- env.reset()
        # falls back to fresh entropy per episode, same as before this existed.
        # `episodes == 1` (every evaluate() call in this project) passes the
        # seed straight through, so `evaluate(episodes=1, seed=X)` reproduces
        # literally the same simulated day as env.reset(seed=X) -- required
        # for comparing different agents' evaluate() calls against each
        # other apples-to-apples. Only multi-episode *training* spins out a
        # distinct-but-deterministic sub-seed per episode, since there we
        # want varied days across episodes, not the same one repeated.
        if seed is None:
            return [None] * episodes
        if episodes == 1:
            return [seed]
        rng = np.random.default_rng(seed)
        return [int(s) for s in rng.integers(0, 2**31 - 1, size=episodes)]

    def _run_episode(self, env, learn: bool, seed: Optional[int] = None) -> dict:
        state, info = env.reset(seed=seed)
        self.on_episode_start(info)
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            action = self.select_action(state, info)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if learn:
                self.update(state, action, reward, next_state, done, info)
            state = next_state
            total_reward += reward
            steps += 1
        return {"total_reward": total_reward, "steps": steps, "final_info": info}

    @abstractmethod
    def save(self, path) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self, path) -> None:
        raise NotImplementedError
