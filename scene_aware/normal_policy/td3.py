"""Vanilla TD3 update and uniform replay (Fujimoto et al., 2018)."""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from ..networks import Actor, Critic, device, soft_update


class ReplayBuffer:
    """Store transitions in float64 and sample with replacement."""

    def __init__(self, state_dim, action_dim, capacity=1_000_000):
        self.capacity = capacity
        self.ptr = self.size = 0
        dims = (state_dim, action_dim, state_dim, 1, 1)
        self.fields = [np.empty((capacity, d), dtype=np.float64) for d in dims]

    def add(self, state, action, next_state, reward, done):
        for field, value in zip(self.fields, (state, action, next_state, reward, 1.0 - done)):
            field[self.ptr] = value
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(field[idx], dtype=torch.float32, device=device) for field in self.fields)


class TD3:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)
        self.max_action = max_action
        self.discount, self.tau = 0.99, 0.005
        self.policy_noise, self.noise_clip = 0.2 * max_action, 0.5 * max_action
        self.policy_freq, self.total_it = 2, 0

    def train(self, replay_buffer, batch_size=256):
        self.total_it += 1
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)
        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
            q1, q2 = self.critic_target(next_state, next_action)
            target = reward + not_done * self.discount * torch.min(q1, q2)

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic.Q1(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
            soft_update(self.critic, self.critic_target, self.tau)
            soft_update(self.actor, self.actor_target, self.tau)
