"""Closed-loop supervision for ranking and local trajectory refinement."""

import torch
import torch.nn.functional as F


def ranking_loss(logits, label):
    hit = label["collision"].to(logits)
    step = label["step"].to(logits)
    distance = label["distance"].to(logits)
    early = torch.where(step >= 0, 1 - step.clamp(0, 80) / 80, 0.0)
    target = hit * (1 + 0.3 * early) + (1 - hit) * 0.1 * torch.exp(-distance.clamp_min(0) / 2)
    positive, negative = logits[hit > 0.5], logits[hit <= 0.5]
    weight = min(12, max(1, len(negative) / len(positive))) if len(positive) else 1
    bce = F.binary_cross_entropy_with_logits(logits, hit, pos_weight=logits.new_tensor(weight))
    distribution = target / target.sum().clamp_min(1e-6)
    listwise = -(distribution * F.log_softmax(logits / 0.5, dim=0)).sum()
    pairwise = 0.0
    if len(positive) and len(negative):
        pairwise = F.softplus(0.05 - positive[:, None] + negative[None, :]).mean()
    return bce + 0.5 * listwise + 0.1 * pairwise


def axes(xy):
    diff = xy.diff(dim=-2)
    tangent = torch.cat([diff[..., :1, :], diff[..., 1:, :] + diff[..., :-1, :], diff[..., -1:, :]], -2)
    yaw = torch.atan2(tangent[..., 1], tangent[..., 0] + 1e-6)
    return torch.stack([yaw.cos(), yaw.sin()], -1), torch.stack([-yaw.sin(), yaw.cos()], -1)


def footprint_gap(edited, ego, sizes):
    # Signed separation on the two local axes of each vehicle.
    forward, side = axes(edited)
    ego_forward, ego_side = axes(ego)
    ego_half, other_half = sizes.clamp_min(0.1) / 2
    gaps = []
    for axis in (forward, side, ego_forward, ego_side):

        def projection(vector):
            return (vector * axis).sum(-1).abs()

        radius = other_half[:, 0] * projection(forward) + other_half[:, 1] * projection(side)
        radius += ego_half[:, 0] * projection(ego_forward) + ego_half[:, 1] * projection(ego_side)
        gaps.append(projection(edited - ego) - radius)
    return torch.stack(gaps, dim=-1).max(-1).values


def refinement_loss(base, edited, logits, ego, valid, sizes):
    gap = footprint_gap(edited, ego, sizes)[:, valid].clamp(-20, 20)
    closest = -0.35 * torch.logsumexp(-gap / 0.35, dim=1)
    guide = F.softplus((closest + 0.30) / 0.35).mean()
    risk = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
    delta = edited - base
    regularizer = delta.square().mean() + delta.diff(dim=1).square().mean()
    return guide + 0.1 * risk + 0.008 * regularizer
