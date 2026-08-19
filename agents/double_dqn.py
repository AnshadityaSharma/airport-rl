"""Phase 5: Double DQN. Same network, replay buffer, target-sync
schedule, and continuous_state_vector() encoding as agents/dqn.py --
the only change is how the TD target is computed.

Plain DQN picks the bootstrap action AND evaluates it from the same
network (the target network), which systematically overestimates Q-
values whenever that network's errors are correlated across actions
(it always picks whichever action currently looks best, errors and
all). Double DQN decouples the two: the online network picks the
argmax action, the target network only evaluates that specific action.
Everything else -- exploration schedule, replay buffer, save/load,
train/evaluate mode switching -- is identical to DQN, so this subclasses
DQNAgent and overrides update() alone rather than duplicating the file.
"""

import torch

from agents.dqn import DQNAgent


class DoubleDQNAgent(DQNAgent):
    name = "double_dqn"

    def update(self, state, action, reward, next_state, done, info=None) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)
        if len(self.replay_buffer) < self.min_replay_size:
            return  # warm up the buffer before the first gradient step

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        states_t = torch.as_tensor(states)
        actions_t = torch.as_tensor(actions).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards)
        next_states_t = torch.as_tensor(next_states)
        dones_t = torch.as_tensor(dones)

        q_values = self.q_network(states_t).gather(1, actions_t).squeeze(1)
        with torch.no_grad():
            # Decoupled from plain DQN: the ONLINE network chooses which
            # action is best at next_state, the TARGET network only
            # supplies that action's value -- the fix for max-operator
            # overestimation bias.
            next_actions = self.q_network(next_states_t).argmax(dim=1, keepdim=True)
            next_q_values = self.target_network(next_states_t).gather(1, next_actions).squeeze(1)
            targets = rewards_t + self.gamma * next_q_values * (1.0 - dones_t)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._step_count += 1
        if self._step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
