"""Risk-structured replay and residual TD3 updates."""

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .networks import device, soft_update
from .risk_conditioned_td3 import RiskConditionedTD3


class GatedReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size):
        if max_size < 1:
            raise ValueError("Buffer capacity must be positive")
        self.capacity = int(max_size)
        self.ptr = self.size = 0
        dims = (state_dim, action_dim, state_dim, 1, 1, 1, 1)
        self.fields = [np.empty((self.capacity, d), dtype=np.float32) for d in dims]

    def __len__(self):
        return self.size

    def add(self, state, action, next_state, reward, done, gate, next_gate):
        row = (state, action, next_state, reward, 1.0 - done, gate, next_gate)
        for field, value in zip(self.fields, row):
            field[self.ptr] = value
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count):
        if not self.size or count < 1:
            raise ValueError("Sampling requires transitions and a positive batch size")
        idx = np.random.choice(self.size, count, replace=self.size < count)
        return tuple(torch.as_tensor(field[idx], device=device) for field in self.fields)


def sample_mixed_gated_batch(
    safe_buffer: GatedReplayBuffer,
    danger_buffer: GatedReplayBuffer,
    batch_size: int,
    danger_ratio: float,
):
    if batch_size < 2:
        raise ValueError("A mixed batch needs at least two transitions")
    total_size = len(safe_buffer) + len(danger_buffer)
    if total_size < batch_size:
        raise ValueError(f"可用回放样本不足: total={total_size}, batch_size={batch_size}")
    if len(safe_buffer) == 0:
        return danger_buffer.sample(batch_size)
    if len(danger_buffer) == 0:
        return safe_buffer.sample(batch_size)

    danger_count = int(round(batch_size * float(danger_ratio)))
    danger_count = min(max(danger_count, 1), batch_size - 1)
    safe_count = batch_size - danger_count

    safe_batch = safe_buffer.sample(safe_count)
    danger_batch = danger_buffer.sample(danger_count)
    merged = tuple(torch.cat([safe_batch[idx], danger_batch[idx]], dim=0) for idx in range(len(safe_batch)))
    permutation = torch.randperm(batch_size, device=merged[0].device)
    return tuple(tensor[permutation] for tensor in merged)


def _extract_anchor_state_and_gate(anchor_batch):
    anchor_state = anchor_batch[0]
    anchor_gate = None
    if len(anchor_batch) >= 6:
        candidate = anchor_batch[5]
        if hasattr(candidate, "shape") and candidate.shape[-1] == 1:
            anchor_gate = candidate
    return anchor_state, anchor_gate


def _td_error_loss(current_q, target_q, use_huber_loss):
    if use_huber_loss:
        return F.smooth_l1_loss(current_q, target_q)
    return F.mse_loss(current_q, target_q)


def _maybe_clip_grad(parameters, max_norm):
    if max_norm is None or float(max_norm) <= 0.0:
        return 0.0
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(max_norm))
    if torch.is_tensor(grad_norm):
        return float(grad_norm.detach().cpu().item())
    return float(grad_norm)


class ResidualLearner(RiskConditionedTD3):
    """Update the residual actor and twin critics with the nominal actor frozen."""

    def __init__(self, env, initial):
        super().__init__(env, None)
        state = torch.load(initial, map_location="cpu", weights_only=True)
        if "actor" in state:
            self.base_actor.load_state_dict(state["actor"])
            self.critic.load_state_dict(state["critic"])
            torch.nn.init.zeros_(self.residual_actor.l3.weight)
            torch.nn.init.zeros_(self.residual_actor.l3.bias)
        else:
            self.load_state_dict(state, strict=True)
        self.base_actor.requires_grad_(False)
        self.base_actor_target = self.base_actor
        self.residual_actor.train()
        self.critic.train()
        self.residual_actor_target = copy.deepcopy(self.residual_actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.actor_optimizer = torch.optim.Adam(self.residual_actor.parameters(), lr=6e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1.2e-4)
        self.actor_grad_clip = self.critic_grad_clip = 10.0
        self.tau, self.discount = 0.005, 0.99
        self.policy_noise, self.noise_clip = 0.12 * self.max_action, 0.28 * self.max_action
        self.policy_freq, self.total_it = 2, 0
        self.residual_reg, self.residual_steer_reg = 0.018, 0.004
        self.target_q_clip, self.use_huber_loss = 80.0, True

    def checkpoint(self):
        weights = {}
        for name in ("base_actor", "residual_actor", "critic"):
            for key, value in getattr(self, name).state_dict().items():
                weights[f"{name}.{key}"] = value.detach().cpu()
        return weights

    def update(self, low_risk, high_risk, anchors, total_steps, batch_size=256, anchor_weight=0.45, bias=0.0):
        ratio = np.clip(0.10 + 0.20 * np.clip(total_steps / 160000, 0.0, 1.0) + bias, 0.05, 0.95)
        batch = sample_mixed_gated_batch(low_risk, high_risk, batch_size, ratio)
        anchor_batch = targets = None
        if len(anchors) and anchor_weight > 0:
            anchor_batch = anchors.sample(min(128, len(anchors)))
            with torch.no_grad():
                targets = self.base_actor(anchor_batch[0])
        return self.train_on_batch(batch, anchor_batch, targets, anchor_weight)

    def target_actor_action(self, state, gate=None):
        gate_tensor = self._prepare_gate(state, gate)
        base_action = self.base_actor_target(state)
        residual_action = self.residual_actor_target(state)
        return (base_action + gate_tensor * self.residual_scale * residual_action).clamp(
            -self.max_action,
            self.max_action,
        )

    def train_on_batch(
        self,
        batch,
        anchor_batch=None,
        anchor_target_actions=None,
        actor_anchor_weight=0.0,
    ):
        self.total_it += 1

        state, action, next_state, reward, not_done, gate, next_gate = batch

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.target_actor_action(next_state, gate=next_gate) + noise).clamp(
                -self.max_action,
                self.max_action,
            )

            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = reward + not_done * self.discount * torch.min(target_q1, target_q2)
            if self.target_q_clip is not None and float(self.target_q_clip) > 0.0:
                target_q = target_q.clamp(-float(self.target_q_clip), float(self.target_q_clip))

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = _td_error_loss(current_q1, target_q, self.use_huber_loss)
        critic_loss = critic_loss + _td_error_loss(current_q2, target_q, self.use_huber_loss)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_grad_norm = _maybe_clip_grad(self.critic.parameters(), self.critic_grad_clip)
        self.critic_optimizer.step()

        metrics = {
            "critic_loss": float(critic_loss.detach().cpu().item()),
            "critic_grad_norm": critic_grad_norm,
        }

        if self.total_it % self.policy_freq != 0:
            return metrics

        policy_action, _, residual_action, gate_tensor = self.actor_action(
            state, gate=gate, return_parts=True
        )
        actor_loss = -self.critic.Q1(state, policy_action).mean()
        if self.residual_reg > 0:
            residual_norm = residual_action.pow(2).mean()
            actor_loss = actor_loss + self.residual_reg * residual_norm
            metrics["residual_reg"] = float(residual_norm.detach().cpu().item())
        if self.residual_steer_reg > 0 and residual_action.shape[1] > 0:
            residual_steer = residual_action[:, :1].pow(2).mean()
            actor_loss = actor_loss + self.residual_steer_reg * residual_steer
            metrics["residual_steer_reg"] = float(residual_steer.detach().cpu().item())

        if (
            actor_anchor_weight > 0
            and anchor_batch is not None
            and anchor_target_actions is not None
            and anchor_target_actions.numel() > 0
        ):
            anchor_state, anchor_gate = _extract_anchor_state_and_gate(anchor_batch)
            anchor_action = self.actor_action(anchor_state, gate=anchor_gate)
            anchor_loss = F.mse_loss(anchor_action, anchor_target_actions)
            actor_loss = actor_loss + actor_anchor_weight * anchor_loss
            metrics["actor_anchor_loss"] = float(anchor_loss.detach().cpu().item())

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        actor_grad_norm = _maybe_clip_grad(
            [
                parameter
                for parameter in self.actor_optimizer.param_groups[0]["params"]
                if parameter.grad is not None
            ],
            self.actor_grad_clip,
        )
        self.actor_optimizer.step()

        soft_update(self.critic, self.critic_target, self.tau)
        soft_update(self.residual_actor, self.residual_actor_target, self.tau)

        metrics["actor_loss"] = float(actor_loss.detach().cpu().item())
        metrics["actor_grad_norm"] = actor_grad_norm
        metrics["gate_mean"] = float(gate_tensor.mean().detach().cpu().item())
        return metrics
