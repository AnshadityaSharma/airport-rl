"""Phase 5: Soft Actor-Critic, DISCRETE-action formulation (Christodoulou,
"Soft Actor-Critic for Discrete Action Settings", 2019) -- unlike DDPG
(agents/ddpg.py), this is a legitimate first-class variant of SAC, not a
workaround: the discrete case lets every expectation over actions that
continuous SAC estimates by sampling be computed EXACTLY instead, since
there are only n_actions of them.

Same continuous_state_vector() encoding as the rest of Phase 5. Three
learned pieces, same as continuous SAC:
  - A stochastic categorical policy pi(a|s) (the actor).
  - Twin Q-networks Q1(s,.), Q2(s,.) (each outputs one Q-value per
    discrete action given only the state -- the discrete analogue of
    continuous SAC's Q(s,a) network, and the reason no Gumbel-Softmax
    trick is needed here: the actor loss and the soft state-value in the
    critic target both need E_{a~pi}[...], which for a finite action set
    is just a probability-weighted SUM over the twin critics' outputs,
    computed directly rather than approximated by one sampled action.
  - An automatically-tuned entropy temperature alpha (log-parameterized
    so it stays positive), pushed up or down so the policy's entropy
    tracks a target entropy rather than needing alpha hand-tuned per
    environment.
Exploration is the policy's own stochasticity (sampling the categorical
distribution during training, taking its argmax at evaluation) -- no
epsilon-greedy override needed, unlike DQN/DDPG.
"""

import random
from collections import deque
from itertools import chain
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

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
        return self.net(x)  # logits


class QNetwork(nn.Module):
    """Q(s, .) -- one value per discrete action, given only the state
    (no action input needed, unlike continuous SAC's critic).
    """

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
        return self.net(x)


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
    # this runs on every single env step (twice -- both twin critics), so the
    # per-tensor Python/dispatch overhead was a measurable share of runtime.
    with torch.no_grad():
        online_params = list(online.parameters())
        target_params = list(target.parameters())
        torch._foreach_mul_(target_params, 1.0 - tau)
        torch._foreach_add_(target_params, online_params, alpha=tau)


class SACAgent(BaseAgent):
    name = "sac"
    MODEL_EXTENSION = ".pt"

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        gamma: float = 0.95,
        tau: float = 0.005,
        target_entropy_ratio: float = 0.98,
        replay_capacity: int = 50_000,
        batch_size: int = 64,
        min_replay_size: int = 1000,
        seed: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.alpha_lr = alpha_lr
        self.gamma = gamma
        self.tau = tau
        self.target_entropy_ratio = target_entropy_ratio
        # 98% of max possible entropy (uniform over n_actions) -- the
        # standard discrete-SAC heuristic (Christodoulou 2019), rather
        # than a hand-picked constant per environment.
        self.target_entropy = target_entropy_ratio * np.log(n_actions)
        self.batch_size = batch_size
        self.min_replay_size = min_replay_size
        self._explore = False

        torch.manual_seed(seed if seed is not None else 0)
        self.rng = np.random.default_rng(seed)

        self.actor = ActorNetwork(state_dim, n_actions, hidden_dim)
        self.critic1 = QNetwork(state_dim, n_actions, hidden_dim)
        self.critic2 = QNetwork(state_dim, n_actions, hidden_dim)
        self.critic1_target = QNetwork(state_dim, n_actions, hidden_dim)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic1_target.eval()
        self.critic2_target = QNetwork(state_dim, n_actions, hidden_dim)
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        self.critic2_target.eval()

        self.log_alpha = torch.zeros(1, requires_grad=True)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(chain(self.critic1.parameters(), self.critic2.parameters()), lr=critic_lr)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

        self.replay_buffer = ReplayBuffer(replay_capacity, seed=seed)

    def select_action(self, state, info=None) -> int:
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(state_t)
        if self._explore:
            dist = Categorical(logits=logits)
            return int(dist.sample().item())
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
        alpha = self.log_alpha.exp()

        # --- critic update: exact soft state-value via probability-
        # weighted sum over all actions, not a sampled next action. ---
        with torch.no_grad():
            next_logits = self.actor(next_states_t)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = F.log_softmax(next_logits, dim=-1)
            next_q1_t = self.critic1_target(next_states_t)
            next_q2_t = self.critic2_target(next_states_t)
            next_q_min = torch.min(next_q1_t, next_q2_t)
            v_next = (next_probs * (next_q_min - alpha * next_log_probs)).sum(dim=1)
            target = rewards_t + self.gamma * (1.0 - dones_t) * v_next

        q1 = self.critic1(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        q2 = self.critic2(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- actor update: minimize E_{a~pi}[alpha*log pi(a|s) - Q_min(s,a)],
        # computed exactly over all actions. ---
        logits = self.actor(states_t)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            q_min_pi = torch.min(self.critic1(states_t), self.critic2(states_t))
        actor_loss = (probs * (alpha.detach() * log_probs - q_min_pi)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # --- temperature update: push policy entropy towards target_entropy. ---
        entropy_deficit = (log_probs.detach() + self.target_entropy)
        alpha_loss = (probs.detach() * (-self.log_alpha * entropy_deficit)).sum(dim=1).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        # Clamp log_alpha after every step. Without this, log_alpha can grow
        # unboundedly whenever the policy's entropy stays persistently below
        # target_entropy (observed on international: alpha reached 1.3e10,
        # completely swamping the Q-values in the actor loss -- alpha*log_probs
        # dwarfed q_min_pi by ~7 orders of magnitude, so the actor loss became
        # pure entropy-maximization and the policy collapsed towards whatever
        # numerical tie-break argmax fell back to, which happened to be NOOP
        # on every step -- an exact behavioral match to the Fixed baseline,
        # not a genuinely learned equivalent policy). [-10, 5] keeps alpha in
        # [~4.5e-5, ~148], comfortably above domestic's natural equilibrium
        # (~21.6, reached without any clamp) while ruling out runaway by
        # several orders of magnitude.
        with torch.no_grad():
            self.log_alpha.clamp_(min=-10.0, max=5.0)

        _polyak_update(self.critic1, self.critic1_target, self.tau)
        _polyak_update(self.critic2, self.critic2_target, self.tau)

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
                "alpha_lr": self.alpha_lr,
                "gamma": self.gamma,
                "tau": self.tau,
                "target_entropy_ratio": self.target_entropy_ratio,
                "batch_size": self.batch_size,
                "min_replay_size": self.min_replay_size,
                "log_alpha": self.log_alpha.item(),
            },
            "actor_state_dict": self.actor.state_dict(),
            "critic1_state_dict": self.critic1.state_dict(),
            "critic2_state_dict": self.critic2.state_dict(),
            "critic1_target_state_dict": self.critic1_target.state_dict(),
            "critic2_target_state_dict": self.critic2_target.state_dict(),
        }, path)

    def load(self, path) -> None:
        payload = torch.load(path, weights_only=False)
        params = payload["params"]
        self.state_dim = params["state_dim"]
        self.n_actions = params["n_actions"]
        self.hidden_dim = params["hidden_dim"]
        self.actor_lr = params["actor_lr"]
        self.critic_lr = params["critic_lr"]
        self.alpha_lr = params["alpha_lr"]
        self.gamma = params["gamma"]
        self.tau = params["tau"]
        self.target_entropy_ratio = params["target_entropy_ratio"]
        self.target_entropy = self.target_entropy_ratio * np.log(self.n_actions)
        self.batch_size = params["batch_size"]
        self.min_replay_size = params["min_replay_size"]

        self.actor = ActorNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.actor.load_state_dict(payload["actor_state_dict"])
        self.critic1 = QNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.critic1.load_state_dict(payload["critic1_state_dict"])
        self.critic2 = QNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.critic2.load_state_dict(payload["critic2_state_dict"])
        self.critic1_target = QNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.critic1_target.load_state_dict(payload["critic1_target_state_dict"])
        self.critic1_target.eval()
        self.critic2_target = QNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.critic2_target.load_state_dict(payload["critic2_target_state_dict"])
        self.critic2_target.eval()

        self.log_alpha = torch.tensor([params["log_alpha"]], requires_grad=True)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = optim.Adam(chain(self.critic1.parameters(), self.critic2.parameters()), lr=self.critic_lr)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.alpha_lr)
