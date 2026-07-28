"""Phase 4: tabular Policy Iteration via a certainty-equivalence model
estimated from sampled rollouts. See agents/dp_model.py for why this is
fundamentally different infrastructure from Q-Learning/SARSA/Monte
Carlo (needs an explicit transition model, not just online sampling),
and env/state_encoders.py::dp_state for the compressed state encoding
this operates on -- NOT the same state space as the other tabular
methods; see agents/dp_model.py::DP_STATE_CAVEAT.
"""

import pickle
from pathlib import Path
from typing import Optional

from agents.base_agent import BaseAgent
from agents.dp_model import collect_transitions, policy_iteration
from env.state_encoders import dp_state
from env.gym_wrapper import NOOP


class PolicyIterationAgent(BaseAgent):
    name = "dp_policy_iteration"

    def __init__(self, gamma: float = 0.95, theta: float = 0.01,
                 max_eval_iterations: int = 1000, max_policy_iterations: int = 100):
        self.gamma = gamma
        self.theta = theta
        self.max_eval_iterations = max_eval_iterations
        self.max_policy_iterations = max_policy_iterations
        self.V: dict = {}
        self.policy: dict = {}
        self.convergence_curve: list = []  # # states whose action changed, per sweep -- not a reward curve
        self.convergence_ylabel = "# states with changed action"
        self.convergence_log_scale = False
        self.n_states_modeled = 0

    def fit_from_model(self, model) -> None:
        self.n_states_modeled = len(model.states)
        self.V, self.policy, self.convergence_curve = policy_iteration(
            model, gamma=self.gamma, theta=self.theta,
            max_eval_iterations=self.max_eval_iterations,
            max_policy_iterations=self.max_policy_iterations,
        )

    def fit(self, env, episodes: int, seed: Optional[int] = None) -> None:
        model = collect_transitions(env, episodes, seed=seed)
        self.fit_from_model(model)

    def train(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self.fit(env, episodes, seed=seed)
        return []

    def select_action(self, state, info=None) -> int:
        s = dp_state(info["raw_state"])
        return self.policy.get(s, NOOP)  # unseen state -- no model coverage, fall back to no-op

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": self.name,
            "params": {
                "gamma": self.gamma, "theta": self.theta,
                "max_eval_iterations": self.max_eval_iterations,
                "max_policy_iterations": self.max_policy_iterations,
            },
            "V": self.V,
            "policy": self.policy,
            "convergence_curve": self.convergence_curve,
            "n_states_modeled": self.n_states_modeled,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        params = payload["params"]
        self.gamma = params["gamma"]
        self.theta = params["theta"]
        self.max_eval_iterations = params["max_eval_iterations"]
        self.max_policy_iterations = params["max_policy_iterations"]
        self.V = payload["V"]
        self.policy = payload["policy"]
        self.convergence_curve = payload["convergence_curve"]
        self.n_states_modeled = payload["n_states_modeled"]
