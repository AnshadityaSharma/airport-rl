"""Phase 4: plain TD(0) prediction. Estimates V^pi(s) for a FIXED policy
pi (here, the heuristic baseline) rather than searching for a better
one -- distinct from SARSA/Q-Learning, which are TD *control*. Same
discretized state encoder as the other tabular methods.

This agent never chooses its own actions: select_action() delegates
entirely to the policy being evaluated, and the only thing it learns is
V(s) via the bootstrapped one-step TD update. That's exactly BaseAgent's
default select-then-step-then-update loop, so unlike SARSA/Monte Carlo
it needs no custom _run_episode -- update() alone is enough.
"""

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

from agents.base_agent import BaseAgent


class TDLearningAgent(BaseAgent):
    name = "td_learning"

    def __init__(self, behavior_policy: BaseAgent, alpha: float = 0.1, gamma: float = 0.95):
        self.behavior_policy = behavior_policy  # the fixed policy being evaluated, e.g. HeuristicLaneAgent
        self.alpha = alpha
        self.gamma = gamma
        self.V: dict = defaultdict(float)

    def on_episode_start(self, info=None) -> None:
        self.behavior_policy.on_episode_start(info)

    def select_action(self, state, info=None) -> int:
        return self.behavior_policy.select_action(state, info)

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        target = reward if done else reward + self.gamma * self.V[next_state]
        self.V[state] += self.alpha * (target - self.V[state])

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": self.name,
            "params": {
                "alpha": self.alpha,
                "gamma": self.gamma,
                "behavior_policy": self.behavior_policy.name,
            },
            "V": dict(self.V),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path) -> None:
        # Only restores learned state (V, alpha, gamma) -- behavior_policy
        # is a structural choice fixed at construction, like other agents'
        # architecture parameters (e.g. max_lanes), not something load()
        # reconstructs from scratch. The saved payload still records which
        # policy produced this V, for the record.
        with open(path, "rb") as f:
            payload = pickle.load(f)
        params = payload["params"]
        self.alpha = params["alpha"]
        self.gamma = params["gamma"]
        self.V = defaultdict(float)
        self.V.update(payload["V"])
