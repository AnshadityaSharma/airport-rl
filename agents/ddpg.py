"""Phase 5: DDPG, adapted to this project's DISCRETE action space.

IMPORTANT CAVEAT (parallel to agents/dp_model.py::DP_STATE_CAVEAT for the
DP agents -- read this before comparing DDPG's numbers to anything else
in the table): canonical DDPG is a deterministic-policy-gradient method
for CONTINUOUS action spaces -- the actor outputs a continuous action
vector directly, and the whole method leans on that vector being
differentiable end-to-end into a continuous critic Q(s,a). This
project's action space (env/gym_wrapper.py) is Discrete(3*max_lanes+1);
there is no continuous control here. This file is a **non-canonical
discrete-action adaptation**, not textbook DDPG:

  - The actor outputs LOGITS over the n discrete actions, not a
    continuous action.
  - Those logits are turned into a differentiable STRAIGHT-THROUGH
    Gumbel-Softmax sample (torch.nn.functional.gumbel_softmax(...,
    hard=True)) -- a continuous relaxation that behaves like a hard
    one-hot vector on the forward pass (so the critic sees the same kind
    of vector for both real, replayed discrete actions and the actor's
    own proposed action) but carries a soft gradient on the backward
    pass, which is what lets the actor loss -Q(s, actor(s)) actually
    produce a usable gradient into the actor's parameters. Plain argmax
    would be non-differentiable and give DDPG's core mechanism (push the
    actor towards whatever the critic currently scores highest) nothing
    to differentiate through.
  - The action actually sent to env.step() is always argmax(logits) --
    a real discrete choice, never a soft blend of actions.
  - Exploration is epsilon-greedy (like DQN), not DDPG's usual continuous
    action noise (e.g. Ornstein-Uhlenbeck) -- a deterministic argmax
    policy over discrete actions has no natural continuous noise to add.

This was an explicit, discussed design choice (not a default/guess):
the alternative was building a genuine continuous action-space mode
into AirportSecurityEnv so DDPG/SAC could run canonically, which was
deferred as bigger, separate infrastructure work. Everything else here
-- replay buffer, target networks with Polyak averaging, twin train/
evaluate mode switching -- follows DDPG's actual algorithm shape.
"""

import random
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from agents.base_agent import BaseAgent


class ActorNetwork(nn.Module):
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
        return self.net(x)  # logits, not a continuous action -- see module docstring


class CriticNetwork(nn.Module):
    """Q(s, a) where `a` is a (soft-or-hard) one-hot vector over the
    discrete actions, concatenated with the state -- the discrete
    stand-in for DDPG's usual continuous action input.
    """

    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + n_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action_vector):
        return self.net(torch.cat([state, action_vector], dim=-1)).squeeze(-1)


class ReplayBuffer:
    def __init__(self, capacity: int, seed: Optional[int] = None):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


def _polyak_update(online: nn.Module, target: nn.Module, tau: float) -> None:
    # Fused _foreach_ ops rather than a Python loop over parameter tensors:
    # this runs on every single env step (twice -- actor and critic), so the
    # per-tensor Python/dispatch overhead was a measurable share of runtime.
    with torch.no_grad():
        online_params = list(online.parameters())
        target_params = list(target.parameters())
        torch._foreach_mul_(target_params, 1.0 - tau)
        torch._foreach_add_(target_params, online_params, alpha=tau)


class DDPGAgent(BaseAgent):
    name = "ddpg"
    MODEL_EXTENSION = ".pt"

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        actor_lr: float = 1e-3,
        critic_lr: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.005,
        gumbel_tau: float = 1.0,
        replay_capacity: int = 50_000,
        batch_size: int = 64,
        min_replay_size: int = 1000,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.999,
        seed: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.gamma = gamma
        self.tau = tau
        self.gumbel_tau = gumbel_tau
        self.batch_size = batch_size
        self.min_replay_size = min_replay_size
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self._explore = False

        torch.manual_seed(seed if seed is not None else 0)
        self.rng = np.random.default_rng(seed)

        self.actor = ActorNetwork(state_dim, n_actions, hidden_dim)
        self.actor_target = ActorNetwork(state_dim, n_actions, hidden_dim)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.actor_target.eval()

        self.critic = CriticNetwork(state_dim, n_actions, hidden_dim)
        self.critic_target = CriticNetwork(state_dim, n_actions, hidden_dim)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval()

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.critic_loss_fn = nn.MSELoss()

        self.replay_buffer = ReplayBuffer(replay_capacity, seed=seed)

    def on_episode_start(self, info=None) -> None:
        if self._explore:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def select_action(self, state, info=None) -> int:
        if self._explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(state_t)
        return int(torch.argmax(logits, dim=-1).item())

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)
        if len(self.replay_buffer) < self.min_replay_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states_t = torch.as_tensor(states)
        actions_t = torch.as_tensor(actions)
        rewards_t = torch.as_tensor(rewards)
        next_states_t = torch.as_tensor(next_states)
        dones_t = torch.as_tensor(dones)
        actions_onehot = F.one_hot(actions_t, self.n_actions).float()

        # --- critic update: standard DDPG target, discrete-action-vector stand-in ---
        with torch.no_grad():
            next_logits = self.actor_target(next_states_t)
            next_action_vec = F.gumbel_softmax(next_logits, tau=self.gumbel_tau, hard=True)
            next_q = self.critic_target(next_states_t, next_action_vec)
            target = rewards_t + self.gamma * next_q * (1.0 - dones_t)
        q = self.critic(states_t, actions_onehot)
        critic_loss = self.critic_loss_fn(q, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- actor update: maximize Q(s, actor(s)) via the differentiable
        # straight-through action vector -- the actor never sees a reward
        # directly, only the critic's gradient. ---
        logits = self.actor(states_t)
        action_vec = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=True)
        actor_loss = -self.critic(states_t, action_vec).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        _polyak_update(self.critic, self.critic_target, self.tau)
        _polyak_update(self.actor, self.actor_target, self.tau)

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
                "actor_lr": self.actor_lr,
                "critic_lr": self.critic_lr,
                "gamma": self.gamma,
                "tau": self.tau,
                "gumbel_tau": self.gumbel_tau,
                "batch_size": self.batch_size,
                "min_replay_size": self.min_replay_size,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
            },
            "actor_state_dict": self.actor.state_dict(),
            "actor_target_state_dict": self.actor_target.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "critic_target_state_dict": self.critic_target.state_dict(),
        }, path)

    def load(self, path) -> None:
        payload = torch.load(path, weights_only=False)
        params = payload["params"]
        self.state_dim = params["state_dim"]
        self.n_actions = params["n_actions"]
        self.hidden_dim = params["hidden_dim"]
        self.actor_lr = params["actor_lr"]
        self.critic_lr = params["critic_lr"]
        self.gamma = params["gamma"]
        self.tau = params["tau"]
        self.gumbel_tau = params["gumbel_tau"]
        self.batch_size = params["batch_size"]
        self.min_replay_size = params["min_replay_size"]
        self.epsilon = params["epsilon"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.actor = ActorNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.actor.load_state_dict(payload["actor_state_dict"])
        self.actor_target = ActorNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.actor_target.load_state_dict(payload["actor_target_state_dict"])
        self.actor_target.eval()

        self.critic = CriticNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.critic.load_state_dict(payload["critic_state_dict"])
        self.critic_target = CriticNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.critic_target.load_state_dict(payload["critic_target_state_dict"])
        self.critic_target.eval()

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr)
