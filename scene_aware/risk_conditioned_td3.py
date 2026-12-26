"""DASH risk-conditioned TD3 with a frozen base policy and a gated residual."""

import torch
from torch import nn

from .networks import Actor, Critic, device


class RiskConditionedTD3(nn.Module):
    def __init__(self, env, weights):
        super().__init__()
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        self.max_action = float(env.action_space.high[0])
        self.residual_scale = 0.18
        self.base_actor = Actor(state_dim, action_dim, self.max_action)
        self.residual_actor = Actor(state_dim, action_dim, self.max_action)
        self.critic = Critic(state_dim, action_dim)
        if weights is not None:
            state = torch.load(weights / "policy.pt", map_location="cpu", weights_only=True)
            self.load_state_dict(state, strict=True)
        self.to(device).eval()

    def _prepare_gate(self, state, gate):
        if gate is None:
            gate_tensor = torch.zeros((state.shape[0], 1), dtype=torch.float32, device=state.device)
        else:
            if not torch.is_tensor(gate):
                gate = torch.as_tensor(gate, dtype=torch.float32, device=state.device)
            gate_tensor = gate.view(-1, 1).to(state.device)
            if gate_tensor.shape[0] == 1 and state.shape[0] > 1:
                gate_tensor = gate_tensor.repeat(state.shape[0], 1)
        return gate_tensor.clamp(0.0, 1.0)

    def actor_action(self, state, gate=None, return_parts=False):
        gate_tensor = self._prepare_gate(state, gate)
        base_action = self.base_actor(state)
        residual_action = self.residual_actor(state)
        action = (base_action + gate_tensor * self.residual_scale * residual_action).clamp(
            -self.max_action,
            self.max_action,
        )
        if return_parts:
            return action, base_action, residual_action, gate_tensor
        return action

    def forward(self, state, gate=None):
        return self.actor_action(state, gate=gate)

    @torch.no_grad()
    def select_action(self, state, gate=0.0):
        state = torch.as_tensor(state, dtype=torch.float32, device=device).reshape(1, -1)
        return self(state, gate=gate).cpu().numpy().flatten()
