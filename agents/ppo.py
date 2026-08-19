"""Phase 5: Proximal Policy Optimization (PPO). Same continuous_state_
vector() encoding and shared-trunk actor-critic network shape as
agents/actor_critic.py, but a genuinely different training shape: PPO is
on-policy and batch-based, collecting a rollout under the CURRENT
policy, then taking several epochs of minibatch gradient steps against
that fixed batch using a clipped surrogate objective -- not a single
gradient step per env.step() the way DQN/A2C do.

REVISION NOTE (2026-07-29): the first version of this file used a single
144-step episode as the entire rollout batch (one simulated day = one
PPO update). That collapsed on the domestic config -- reward went from
-227.6 (first 100 episodes) to -8422.3 (last 100), and the final greedy
policy used only 2 of 5 lanes and scored -4459 on a config where every
other algorithm scores +70 to +94. Root cause: a 144-step batch is far
smaller/noisier than PPO normally trains on (typically thousands of
steps across parallel envs per update), and this environment's
occasional large-magnitude reward swings (crowding penalties) turned
that into a genuine instability, not just slow learning -- the policy
drifted into a degenerate lane-usage pattern and had no way back out.

Fix, confirmed with the user: accumulate `rollout_episodes` full
episodes (not just one) before each PPO update, and clip the gradient
norm before each optimizer step (torch.nn.utils.clip_grad_norm_) so a
single large-magnitude reward can't produce an outsized update. GAE is
computed PER EPISODE (bootstrapping V=0 at each episode's own end, so
one episode's advantages never bleed into another's), then all episodes
in the rollout are concatenated before minibatch epochs run and before
advantages are normalized -- normalizing over the whole rollout batch
rather than one 144-step episode gives the advantage scale far more
signal to normalize against.

One episode here is a fixed 144-step simulated day (env/gym_wrapper.py).
This still overrides `_run_episode` rather than `update()` (PPO needs
whole episodes' advantages before any gradient step, not a per-step
update), but instead of updating every episode, it buffers episodes and
only fires `_ppo_update_batch` once `rollout_episodes` have accumulated.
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


class PPOAgent(BaseAgent):
    name = "ppo"
    MODEL_EXTENSION = ".pt"

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.95,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        epochs: int = 4,
        minibatch_size: int = 64,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        rollout_episodes: int = 8,
        max_grad_norm: float = 0.5,
        seed: Optional[int] = None,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.rollout_episodes = rollout_episodes
        self.max_grad_norm = max_grad_norm

        torch.manual_seed(seed if seed is not None else 0)
        self.rng = np.random.default_rng(seed)

        self.network = ActorCriticNetwork(state_dim, n_actions, hidden_dim)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

        self._rollout_buffer: list = []  # list of per-episode trajectory dicts, awaiting a batched update

    def select_action(self, state, info=None) -> int:
        # Only used for a one-off external call; _run_episode below does
        # its own action selection inline since it also needs the log-
        # prob and value estimate from the same forward pass.
        state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            logits, _value = self.network(state_t)
        return int(torch.argmax(logits, dim=-1).item())

    def _run_episode(self, env, learn: bool, seed: Optional[int] = None) -> dict:
        state, info = env.reset(seed=seed)
        self.on_episode_start(info)
        states, actions, rewards, dones, old_log_probs, old_values = [], [], [], [], [], []
        done = False
        total_reward = 0.0
        steps = 0
        while not done:
            state_t = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
            with torch.no_grad():
                logits, value = self.network(state_t)
                if learn:
                    dist = Categorical(logits=logits)
                    action_t = dist.sample()
                    log_prob = dist.log_prob(action_t).item()
                else:
                    action_t = torch.argmax(logits, dim=-1)
                    log_prob = 0.0
            action = int(action_t.item())
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if learn:
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                dones.append(done)
                old_log_probs.append(log_prob)
                old_values.append(value.item())
            state = next_state
            total_reward += reward
            steps += 1

        if learn:
            self._rollout_buffer.append({
                "states": states, "actions": actions, "rewards": rewards,
                "dones": dones, "old_log_probs": old_log_probs, "old_values": old_values,
            })
            if len(self._rollout_buffer) >= self.rollout_episodes:
                self._ppo_update_batch(self._rollout_buffer)
                self._rollout_buffer = []
        return {"total_reward": total_reward, "steps": steps, "final_info": info}

    @staticmethod
    def _episode_gae(rewards, dones, old_values, gamma, gae_lambda):
        """GAE advantages + returns for ONE episode -- bootstraps V=0 at
        this episode's own end, so it never leaks into a different
        episode's advantages once episodes get concatenated.
        """
        n = len(rewards)
        values_ext = np.array(old_values + [0.0], dtype=np.float32)
        rewards_arr = np.array(rewards, dtype=np.float32)
        dones_arr = np.array(dones, dtype=np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            next_non_terminal = 1.0 - dones_arr[t]
            delta = rewards_arr[t] + gamma * values_ext[t + 1] * next_non_terminal - values_ext[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + np.array(old_values, dtype=np.float32)
        return advantages, returns

    def _ppo_update_batch(self, episodes: list) -> None:
        all_states, all_actions, all_old_log_probs = [], [], []
        all_advantages, all_returns = [], []
        for ep in episodes:
            adv, ret = self._episode_gae(ep["rewards"], ep["dones"], ep["old_values"], self.gamma, self.gae_lambda)
            all_states.extend(ep["states"])
            all_actions.extend(ep["actions"])
            all_old_log_probs.extend(ep["old_log_probs"])
            all_advantages.append(adv)
            all_returns.append(ret)

        advantages = np.concatenate(all_advantages)
        returns = np.concatenate(all_returns)
        # Normalize over the WHOLE rollout batch (many episodes), not one
        # episode -- a much larger, more representative sample of the
        # advantage scale than a single 144-step day gives.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        states_t = torch.as_tensor(np.array(all_states, dtype=np.float32))
        actions_t = torch.as_tensor(np.array(all_actions, dtype=np.int64))
        old_log_probs_t = torch.as_tensor(np.array(all_old_log_probs, dtype=np.float32))
        returns_t = torch.as_tensor(returns, dtype=torch.float32)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32)

        n = len(all_states)
        idxs = np.arange(n)
        for _epoch in range(self.epochs):
            self.rng.shuffle(idxs)
            for start in range(0, n, self.minibatch_size):
                mb = idxs[start:start + self.minibatch_size]
                logits, values = self.network(states_t[mb])
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions_t[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_log_probs - old_log_probs_t[mb])
                surr1 = ratio * advantages_t[mb]
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages_t[mb]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = (returns_t[mb] - values).pow(2).mean()
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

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
                "gae_lambda": self.gae_lambda,
                "clip_epsilon": self.clip_epsilon,
                "epochs": self.epochs,
                "minibatch_size": self.minibatch_size,
                "value_coef": self.value_coef,
                "entropy_coef": self.entropy_coef,
                "rollout_episodes": self.rollout_episodes,
                "max_grad_norm": self.max_grad_norm,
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
        self.gae_lambda = params["gae_lambda"]
        self.clip_epsilon = params["clip_epsilon"]
        self.epochs = params["epochs"]
        self.minibatch_size = params["minibatch_size"]
        self.value_coef = params["value_coef"]
        self.entropy_coef = params["entropy_coef"]
        self.rollout_episodes = params.get("rollout_episodes", 8)
        self.max_grad_norm = params.get("max_grad_norm", 0.5)

        self.network = ActorCriticNetwork(self.state_dim, self.n_actions, self.hidden_dim)
        self.network.load_state_dict(payload["network_state_dict"])
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
        self._rollout_buffer = []
