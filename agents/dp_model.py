"""Shared certainty-equivalence MDP model and DP algorithms for the two
DP agents (Value Iteration, Policy Iteration). Both operate on the SAME
coarse dp_state() encoding (env/state_encoders.py) and the SAME
empirically-estimated transition/reward model built here from sampled
rollouts -- this is the one place that logic lives, not duplicated
between the two agent files.

IMPORTANT CAVEAT, repeated in every DP run's tracked metrics.json: this
model only covers (state, action) pairs actually observed while
collecting data (a certainty-equivalence model, not full-coverage), over
dp_state()'s deliberately compressed aggregate state (total queue bucket
+ open-lane count + time bucket -- no per-lane detail). This is NOT the
same state space Q-Learning/SARSA/Monte Carlo operate on. DP results are
not apples-to-apples against the other tabular methods without this
caveat.
"""

from collections import defaultdict
from typing import Optional

import numpy as np

from env.state_encoders import dp_state

DP_STATE_CAVEAT = (
    "DP agents (Value/Policy Iteration) operate on a compressed, DP-only "
    "state encoding (env/state_encoders.py::dp_state -- total queue bucket "
    "+ open-lane count + time bucket, no per-lane detail), fit from a "
    "certainty-equivalence model estimated only over empirically reachable "
    "(state, action) pairs -- not the fine-grained discretize_state() space "
    "Q-Learning/SARSA/Monte Carlo use, and not full state-space coverage. "
    "Not apples-to-apples with the other tabular methods without this caveat."
)


class CertaintyEquivalenceModel:
    """Empirically estimated P(s'|s,a) and R(s,a), built from observed
    (s, a, r, s', done) transitions. Terminal transitions contribute their
    reward but no continuation value -- see bellman_value().
    """

    def __init__(self, n_actions: int):
        self.n_actions = n_actions
        self._transition_counts: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self._reward_sum: dict = defaultdict(lambda: defaultdict(float))
        self._visit_count: dict = defaultdict(lambda: defaultdict(int))

    def observe(self, s, a, r: float, s_next, done: bool) -> None:
        self._reward_sum[s][a] += r
        self._visit_count[s][a] += 1
        if not done:
            self._transition_counts[s][a][s_next] += 1

    @property
    def states(self) -> list:
        return list(self._visit_count.keys())

    def actions_tried(self, s) -> list:
        return list(self._visit_count[s].keys())

    def expected_reward(self, s, a) -> float:
        n = self._visit_count[s][a]
        return self._reward_sum[s][a] / n if n else 0.0

    def transition_probs(self, s, a) -> dict:
        """{s': P(s'|s,a)} over non-terminal outcomes. The remaining
        probability mass (episodes that ended on this transition)
        implicitly contributes 0 continuation value -- handled by simply
        not appearing here, since bellman_value() sums only over this dict.
        """
        n = self._visit_count[s][a]
        if n == 0:
            return {}
        return {s_next: count / n for s_next, count in self._transition_counts[s][a].items()}

    def bellman_value(self, s, a, V: dict, gamma: float) -> float:
        r = self.expected_reward(s, a)
        continuation = sum(p * V.get(s_next, 0.0) for s_next, p in self.transition_probs(s, a).items())
        return r + gamma * continuation


def collect_transitions(env, episodes: int, seed: Optional[int] = None, label: str = "dp_model") -> CertaintyEquivalenceModel:
    """Random-action rollouts purely for model estimation -- NOT the
    agent's own policy, so per-episode reward here is not a training
    curve in the TD/MC sense. Broad, unbiased action coverage is what a
    certainty-equivalence model needs; epsilon-greedy-with-decay
    (converging toward exploitation) would leave gaps in exactly the
    (state, action) pairs a policy search most needs data for.
    """
    import time
    from agents.base_agent import BaseAgent  # local import: avoid a module-load cycle
    from runner.experiment_tracking import log_heartbeat

    model = CertaintyEquivalenceModel(n_actions=env.action_space.n)
    rng = np.random.default_rng(seed)
    episode_seeds = BaseAgent._episode_seeds(episodes, seed)

    t0 = time.time()
    for i, ep_seed in enumerate(episode_seeds, start=1):
        _, info = env.reset(seed=ep_seed)
        s = dp_state(info["raw_state"])
        done = False
        while not done:
            action = int(rng.integers(env.action_space.n))
            _, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            s_next = dp_state(info["raw_state"])
            model.observe(s, action, reward, s_next, done)
            s = s_next
        log_heartbeat(label, i, episodes, t0)
    return model


def value_iteration(model: CertaintyEquivalenceModel, gamma: float, theta: float = 0.01,
                     max_iterations: int = 1000):
    V = {s: 0.0 for s in model.states}
    deltas = []
    for _ in range(max_iterations):
        delta = 0.0
        for s in model.states:
            actions = model.actions_tried(s)
            if not actions:
                continue
            best = max(model.bellman_value(s, a, V, gamma) for a in actions)
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        deltas.append(delta)
        if delta < theta:
            break
    policy = {
        s: max(model.actions_tried(s), key=lambda a: model.bellman_value(s, a, V, gamma))
        for s in model.states if model.actions_tried(s)
    }
    return V, policy, deltas


def policy_evaluation(model: CertaintyEquivalenceModel, policy: dict, gamma: float,
                       theta: float = 0.01, max_iterations: int = 1000) -> dict:
    V = {s: 0.0 for s in model.states}
    for _ in range(max_iterations):
        delta = 0.0
        for s in model.states:
            a = policy.get(s)
            if a is None:
                continue
            new_v = model.bellman_value(s, a, V, gamma)
            delta = max(delta, abs(new_v - V[s]))
            V[s] = new_v
        if delta < theta:
            break
    return V


def policy_iteration(model: CertaintyEquivalenceModel, gamma: float, theta: float = 0.01,
                      max_eval_iterations: int = 1000, max_policy_iterations: int = 100):
    policy = {s: model.actions_tried(s)[0] for s in model.states if model.actions_tried(s)}
    changed_per_iteration = []
    V = {}
    for _ in range(max_policy_iterations):
        V = policy_evaluation(model, policy, gamma, theta, max_eval_iterations)
        new_policy = {}
        changed = 0
        for s in model.states:
            actions = model.actions_tried(s)
            if not actions:
                continue
            best_a = max(actions, key=lambda a: model.bellman_value(s, a, V, gamma))
            new_policy[s] = best_a
            if new_policy[s] != policy.get(s):
                changed += 1
        policy = new_policy
        changed_per_iteration.append(changed)
        if changed == 0:
            break
    return V, policy, changed_per_iteration
