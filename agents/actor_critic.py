"""Phase 5: one-step online Advantage Actor-Critic (A2C). Same
continuous_state_vector() encoding as DQN/REINFORCE, but learns two
things from a shared trunk instead of one: a policy pi(a|s) (actor) and
a state-value V(s) (critic), updated together from a single-step TD
advantage instead of REINFORCE's full-episode Monte-Carlo return.

Unlike REINFORCE, this needs no end-of-episode buffering at all: the
TD target r + gamma * V(s') is available immediately after one
env.step(), so update() can fire on every single step -- BaseAgent's
default per-step loop, exactly like DQN, needing no episode-trajectory
bookkeeping. The advantage (TD target minus V(s)) plays the same role
REINFORCE's standardized-return baseline does (reducing gradient
variance), but computed online from a learned critic instead of a batch
statistic over the whole episode.

Entropy bonus (standard A2C regularizer) keeps the policy from
collapsing to a deterministic choice too early, which would stop
exploration before the critic's value estimates are reliable.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from agents.base_agent import BaseAgent


class ActorCriticNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden_dim, n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


class ActorCriticAgent(BaseAgent):
    name = "actor_critic"
    MODEL_EXTENSION = ".pt"

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.95,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        seed: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self._explore = False

        torch.manual_seed(seed if seed is not None else 0)
        self.rng = np.random.default_rng(seed)

        self.network = ActorCriticNetwork(state_dim, n_actions, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

    def select_action(self, state, info=None) -> int:
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        logits, _value = self.network(state_t)
        if self._explore:
            dist = Categorical(logits=logits)
            return int(dist.sample().item())
        return int(torch.argmax(logits, dim=-1).item())

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        next_state_t = torch.as_tensor(np.asarray(next_state, dtype=np.float32)).unsqueeze(0)

        logits, value = self.network(state_t)
        with torch.no_grad():
            _, next_value = self.network(next_state_t)
            next_value = next_value if not done else torch.zeros_like(next_value)
        td_target = reward + self.gamma * next_value
        advantage = td_target - value

        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(torch.tensor([action]))
        entropy = dist.entropy()

        actor_loss = -(log_prob * advantage.detach()).mean()
        critic_loss = advantage.pow(2).mean()
        loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy.mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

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
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
            },
            "network_state_dict": self.network.state_dict(),
        }, path)

    def load(self, path) -> None:
        payload = torch.load(path, weights_only=False)
        params = payload["params"]
        self.state_dim = params["state_dim"]
        self.n_actions = params["n_actions"]
        self.hidden_dim = params["hidden_dim"]
        self.lr = params["lr"]
        self.gamma = params["gamma"]
        self.value_coef = params["value_coef"]
        self.entropy_coef = params["entropy_coef"]

        self.network = ActorCriticNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.network.load_state_dict(payload["network_state_dict"])
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
