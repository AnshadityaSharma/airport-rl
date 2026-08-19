"""Phase 6: multi-armed bandit lane-routing variant (exp_id 15).

Design, confirmed with the user 2026-07-29 (bandit-restricted full env,
option 2 of three considered): reuse AirportSecurityEnv exactly as-is,
but restrict the agent to ONLY the "redirect next passenger to lane i"
actions (encode_redirect in env/gym_wrapper.py) -- all `max_lanes` lanes
stay open for the whole episode (the sim's default at reset), open/
close/no-op are never emitted. Each redirect is treated as one pull of
arm `lane_id`, and the reward that step (from the shared reward
function every other agent uses) is credited to that arm.

CAVEAT -- read before comparing regret/reward curves to a textbook
bandit example (same spirit as agents/dp_model.py::DP_STATE_CAVEAT and
agents/ddpg.py's discrete-action caveat): this is NOT a stationary
reward-per-arm setting. The reward each step reflects the WHOLE
system's average wait/crowding/throughput that step, not the pulled
lane's own isolated outcome -- and the environment itself is
non-stationary across a simulated day (the arrival-rate curve varies by
hour, so even the *same* arm pulled at 3am vs 8am faces a different
effective reward distribution). Expect noisier, less clean regret
curves than idealized bandit examples for exactly this reason -- that's
the expected result of this design choice, not a bug in the strategies
below.

Three classic exploration strategies, sharing one running per-arm value
estimate (BanditAgent._choose_lane_explore is the only thing that
differs between them):
  - Epsilon-greedy: explore uniformly at random with probability
    epsilon, otherwise exploit the current best arm.
  - UCB1: exploit value_estimate + an uncertainty bonus that shrinks as
    an arm gets pulled more, forcing every arm to be tried at least once
    before any bonus math starts.
  - Thompson Sampling (Gaussian): treat each arm's reward as
    approximately Normal with unknown mean/variance, track both via
    Welford's online algorithm, and choose the arm whose SAMPLED mean
    (from its current posterior-uncertainty estimate) is highest --
    naturally explores arms whose estimate is still uncertain.
At evaluation time (self._explore = False, same convention as every
other tabular agent), all three just exploit the learned value_estimate
directly -- no more randomness/bonus/sampling.
"""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from agents.base_agent import BaseAgent
from env.gym_wrapper import encode_redirect


class BanditAgent(BaseAgent):
    """Shared machinery: redirect-only action selection, per-arm running
    mean reward, train/evaluate explore toggle, save/load. Subclasses
    implement `_choose_lane_explore` (which arm to pull while training)
    and may override the `_params`/`_extra_state` hooks to persist
    strategy-specific state.
    """

    MODEL_EXTENSION = ".pkl"

    def __init__(self, max_lanes: int, seed: Optional[int] = None):
        self.max_lanes = max_lanes
        self.counts = np.zeros(max_lanes)
        self.value_estimates = np.zeros(max_lanes)
        self.rng = np.random.default_rng(seed)
        self._explore = False

    def select_action(self, state, info=None) -> int:
        if self._explore:
            lane = self._choose_lane_explore()
        else:
            lane = int(np.argmax(self.value_estimates))
        return encode_redirect(lane, self.max_lanes)

    def _choose_lane_explore(self) -> int:
        raise NotImplementedError

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        lane = action - (2 * self.max_lanes + 1)  # inverse of encode_redirect
        old_mean = self.value_estimates[lane]
        self.counts[lane] += 1
        n = self.counts[lane]
        self.value_estimates[lane] += (reward - old_mean) / n
        self._after_update(lane, reward, old_mean)

    def _after_update(self, lane: int, reward: float, old_mean: float) -> None:
        pass

    def train(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self._explore = True
        try:
            return super().train(env, episodes, seed=seed)
        finally:
            self._explore = False

    def evaluate(self, env, episodes: int = 1, seed: Optional[int] = None) -> list[dict]:
        self._explore = False
        return super().evaluate(env, episodes, seed=seed)

    def _params(self) -> dict:
        return {"max_lanes": self.max_lanes}

    def _load_params(self, params: dict) -> None:
        pass

    def _extra_state(self) -> dict:
        return {}

    def _load_extra_state(self, payload: dict) -> None:
        pass

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": self.name,
            "params": self._params(),
            "counts": self.counts,
            "value_estimates": self.value_estimates,
        }
        payload.update(self._extra_state())
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    def load(self, path) -> None:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        params = payload["params"]
        self.max_lanes = params["max_lanes"]
        self._load_params(params)
        self.counts = payload["counts"]
        self.value_estimates = payload["value_estimates"]
        self._load_extra_state(payload)


class EpsilonGreedyBanditAgent(BanditAgent):
    name = "bandit_epsilon_greedy"

    def __init__(self, max_lanes: int, epsilon: float = 0.1, seed: Optional[int] = None):
        super().__init__(max_lanes, seed)
        self.epsilon = epsilon

    def _choose_lane_explore(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.max_lanes))
        return int(np.argmax(self.value_estimates))

    def _params(self) -> dict:
        return {**super()._params(), "epsilon": self.epsilon}

    def _load_params(self, params: dict) -> None:
        self.epsilon = params["epsilon"]


class UCBBanditAgent(BanditAgent):
    name = "bandit_ucb"

    def __init__(self, max_lanes: int, c: float = 2.0, seed: Optional[int] = None):
        super().__init__(max_lanes, seed)
        self.c = c
        self.total_pulls = 0

    def _choose_lane_explore(self) -> int:
        if np.any(self.counts == 0):
            return int(np.argmin(self.counts))  # force every arm pulled once before UCB math starts
        ucb_scores = self.value_estimates + self.c * np.sqrt(np.log(self.total_pulls + 1) / self.counts)
        return int(np.argmax(ucb_scores))

    def _after_update(self, lane: int, reward: float, old_mean: float) -> None:
        self.total_pulls += 1

    def _params(self) -> dict:
        return {**super()._params(), "c": self.c}

    def _load_params(self, params: dict) -> None:
        self.c = params["c"]

    def _extra_state(self) -> dict:
        return {"total_pulls": self.total_pulls}

    def _load_extra_state(self, payload: dict) -> None:
        self.total_pulls = payload["total_pulls"]


class ThompsonSamplingBanditAgent(BanditAgent):
    name = "bandit_thompson"

    def __init__(self, max_lanes: int, prior_std: float = 200.0, seed: Optional[int] = None):
        super().__init__(max_lanes, seed)
        self.prior_std = prior_std  # wide prior uncertainty before an arm has >= 2 pulls
        self.m2 = np.zeros(max_lanes)  # Welford's running sum of squared deviations, per arm

    def _choose_lane_explore(self) -> int:
        samples = np.empty(self.max_lanes)
        for i in range(self.max_lanes):
            if self.counts[i] < 2:
                std = self.prior_std
            else:
                variance = self.m2[i] / (self.counts[i] - 1)
                std = np.sqrt(variance / self.counts[i]) + 1e-6
            samples[i] = self.rng.normal(self.value_estimates[i], std)
        return int(np.argmax(samples))

    def _after_update(self, lane: int, reward: float, old_mean: float) -> None:
        new_mean = self.value_estimates[lane]
        self.m2[lane] += (reward - old_mean) * (reward - new_mean)

    def _params(self) -> dict:
        return {**super()._params(), "prior_std": self.prior_std}

    def _load_params(self, params: dict) -> None:
        self.prior_std = params["prior_std"]

    def _extra_state(self) -> dict:
        return {"m2": self.m2}

    def _load_extra_state(self, payload: dict) -> None:
        self.m2 = payload["m2"]
