"""Phase 5: REINFORCE (Monte-Carlo policy gradient). Uses the same
continuous_state_vector() encoding as DQN, but learns a stochastic
policy pi(a|s) directly instead of a Q-table/network -- a categorical
distribution over the discrete action space, parameterized by a small
MLP outputting logits.

REINFORCE needs the full episode's rewards before it can compute a
single state's return G_t, which is normally why an agent needs a
custom _run_episode (see agents/monte_carlo.py). This one doesn't: since
update() is called once per step in trajectory order with that step's
own (state, action, reward), it's enough to buffer each step's log-prob
(captured at selection time, still attached to the autograd graph) and
reward, and only fire the actual policy-gradient step when `done` is
True -- BaseAgent's default per-step loop already calls update() in the
right order for that to work.

Returns are standardized (mean 0, std 1) before scaling each log-prob --
the "REINFORCE with baseline" variant (Sutton & Barto section 13.4),
using the batch's own mean return as the baseline. Reward scale here
ranges into the thousands (crowding penalties, throughput bonuses over a
144-step day), so skipping this would make the gradient scale swing
wildly between low-traffic and high-traffic episodes.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from agents.base_agent import BaseAgent


class PolicyNetwork(nn.Module):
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
        return self.net(x)  # logits -- caller builds the Categorical


class ReinforceAgent(BaseAgent):
    name = "reinforce"
    MODEL_EXTENSION = ".pt"

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.95,
        seed: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self._explore = False

        torch.manual_seed(seed if seed is not None else 0)
        self.rng = np.random.default_rng(seed)

        self.policy_network = PolicyNetwork(state_dim, n_actions, hidden_dim)
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=lr)

        self._episode_log_probs: list = []
        self._episode_rewards: list = []

    def on_episode_start(self, info=None) -> None:
        self._episode_log_probs = []
        self._episode_rewards = []

    def select_action(self, state, info=None) -> int:
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        logits = self.policy_network(state_t)
        if self._explore:
            dist = Categorical(logits=logits)
            action = dist.sample()
            self._episode_log_probs.append(dist.log_prob(action).squeeze(0))
            return int(action.item())
        # Evaluation: take the policy's mode rather than sampling, same
        # convention every other agent uses (epsilon=0 at eval time).
        return int(torch.argmax(logits, dim=-1).item())

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        self._episode_rewards.append(reward)
        if not done:
            return  # can't compute returns or take a gradient step mid-episode

        returns = []
        g = 0.0
        for r in reversed(self._episode_rewards):
            g = r + self.gamma * g
            returns.insert(0, g)
        returns_t = torch.tensor(returns, dtype=torch.float32)
        if returns_t.numel() > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std(unbiased=False) + 1e-8)

        log_probs_t = torch.stack(self._episode_log_probs)
        loss = -(log_probs_t * returns_t).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._episode_log_probs = []
        self._episode_rewards = []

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
        torch.save({
            "agent_type": self.name,
            "params": {
                "state_dim": self.state_dim,
                "n_actions": self.n_actions,
                "hidden_dim": self.hidden_dim,
                "lr": self.lr,
                "gamma": self.gamma,
            },
            "policy_network_state_dict": self.policy_network.state_dict(),
        }, path)

    def load(self, path) -> None:
        payload = torch.load(path, weights_only=False)
        params = payload["params"]
        self.state_dim = params["state_dim"]
        self.n_actions = params["n_actions"]
        self.hidden_dim = params["hidden_dim"]
        self.lr = params["lr"]
        self.gamma = params["gamma"]

        self.policy_network = PolicyNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.policy_network.load_state_dict(payload["policy_network_state_dict"])
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=self.lr)
