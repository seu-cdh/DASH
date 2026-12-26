import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from advgen.modeling.lib import LayerNorm, MLP


class RiskRankingNetwork(nn.Module):
    """Learned risk ranker for a fixed set of DenseTNT candidates."""

    def __init__(
        self,
        hidden_size: int,
        future_frame_num: int,
        metric_dim: int = 6,
        ctrl_stride: int = 5,
        num_attention_heads: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.future_frame_num = future_frame_num
        self.ctrl_stride = max(int(ctrl_stride), 1)
        self.ctrl_points = max(int(math.ceil(float(future_frame_num) / float(self.ctrl_stride))), 2)

        traj_dim = self.ctrl_points * 8
        self.pair_feature_dim = 16
        interaction_dim = self.ctrl_points * self.pair_feature_dim
        self.traj_encoder = nn.Sequential(
            MLP(traj_dim, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.metric_encoder = nn.Sequential(
            MLP(metric_dim, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.interaction_encoder = nn.Sequential(
            MLP(interaction_dim, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.frame_interaction_encoder = nn.Sequential(
            MLP(self.pair_feature_dim, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.frame_risk_head = nn.Sequential(
            MLP(hidden_size, hidden_size),
            nn.Linear(hidden_size, 1),
        )
        self.direct_interaction_scorer = nn.Sequential(
            MLP(interaction_dim, hidden_size),
            MLP(hidden_size, hidden_size),
            nn.Linear(hidden_size, 1),
        )
        self.scene_encoder = nn.Sequential(
            MLP(hidden_size * 2, hidden_size),
            MLP(hidden_size, hidden_size),
        )

        attn_heads = max(1, min(num_attention_heads, hidden_size // 16))
        self.set_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=attn_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.token_norm = LayerNorm(hidden_size)
        self.rank_head = nn.Sequential(
            MLP(hidden_size * 2, hidden_size),
            MLP(hidden_size, hidden_size),
            nn.Linear(hidden_size, 1),
        )

    def _scene_feature(self, scene_token: Tensor, pair_token: Optional[Tensor]) -> Tensor:
        if pair_token is None:
            pair_token = torch.zeros_like(scene_token)
        scene_input = torch.cat([scene_token, pair_token], dim=-1)
        return self.scene_encoder(scene_input.unsqueeze(0)).squeeze(0)

    def _control_indices(self, trajs: Tensor) -> Tensor:
        horizon = trajs.shape[1]
        return (
            torch.linspace(
                0,
                horizon - 1,
                steps=self.ctrl_points,
                device=trajs.device,
                dtype=torch.float,
            )
            .round()
            .long()
        )

    def _encode_trajectory(self, trajs: Tensor) -> Tensor:
        num_candidates = trajs.shape[0]
        indices = self._control_indices(trajs)
        ctrl_xy = trajs[:, indices]
        rel_xy = ctrl_xy - ctrl_xy[:, :1]

        vel = torch.zeros_like(ctrl_xy)
        if ctrl_xy.shape[1] > 1:
            dt = torch.clamp((indices[1:] - indices[:-1]).float() * 0.1, min=0.1)
            vel[:, 1:] = (ctrl_xy[:, 1:] - ctrl_xy[:, :-1]) / dt.view(1, -1, 1)
            vel[:, 0] = vel[:, 1]

        acc = torch.zeros_like(ctrl_xy)
        if ctrl_xy.shape[1] > 2:
            dt_acc = torch.clamp((indices[2:] - indices[1:-1]).float() * 0.1, min=0.1)
            acc[:, 2:] = (vel[:, 2:] - vel[:, 1:-1]) / dt_acc.view(1, -1, 1)
            acc[:, :2] = acc[:, 2:3]

        seq = torch.cat([ctrl_xy, rel_xy, vel, acc], dim=-1)
        return self.traj_encoder(seq.reshape(num_candidates, -1))

    def _pair_interaction_sequence(
        self,
        candidate_trajs: Tensor,
        pair_future_xy: Optional[Tensor],
        pair_future_valid: Optional[Tensor],
    ) -> Tensor:
        num_candidates = candidate_trajs.shape[0]
        if (
            pair_future_xy is None
            or pair_future_valid is None
            or pair_future_xy.numel() == 0
            or pair_future_valid.float().sum() < 2
        ):
            return candidate_trajs.new_zeros((num_candidates, self.ctrl_points, self.pair_feature_dim))

        indices = self._control_indices(candidate_trajs).clamp(max=pair_future_xy.shape[0] - 1)
        cand_ctrl = candidate_trajs[:, indices]
        pair_ctrl = pair_future_xy[indices]
        valid = pair_future_valid[indices].float().view(1, -1, 1)

        cand_vel = torch.zeros_like(cand_ctrl)
        pair_vel = torch.zeros_like(pair_ctrl)
        if cand_ctrl.shape[1] > 1:
            cand_vel[:, 1:] = cand_ctrl[:, 1:] - cand_ctrl[:, :-1]
            cand_vel[:, 0] = cand_vel[:, 1]
            pair_vel[1:] = pair_ctrl[1:] - pair_ctrl[:-1]
            pair_vel[0] = pair_vel[1]

        cand_rel = (cand_ctrl - cand_ctrl[:, :1]) * valid
        pair_rel = (pair_ctrl - pair_ctrl[:1]).unsqueeze(0).expand(num_candidates, -1, -1) * valid
        rel_xy = (pair_ctrl.unsqueeze(0) - cand_ctrl) * valid
        rel_vel = (pair_vel.unsqueeze(0) - cand_vel) * valid
        dist = torch.norm(rel_xy, dim=-1, keepdim=True)
        dist_trend = torch.zeros_like(dist)
        if dist.shape[1] > 1:
            dist_trend[:, 1:] = dist[:, :-1] - dist[:, 1:]
            dist_trend[:, 0] = dist_trend[:, 1]
        valid_feat = valid.expand(num_candidates, -1, -1)
        time_feat = (
            torch.linspace(
                0.0,
                1.0,
                self.ctrl_points,
                device=candidate_trajs.device,
                dtype=candidate_trajs.dtype,
            )
            .view(1, -1, 1)
            .expand(num_candidates, -1, -1)
        )
        return torch.cat(
            [
                cand_rel,
                pair_rel,
                rel_xy,
                cand_vel * valid,
                pair_vel.unsqueeze(0).expand_as(cand_vel) * valid,
                rel_vel,
                dist,
                dist_trend,
                valid_feat,
                time_feat,
            ],
            dim=-1,
        )

    def score_candidates(
        self,
        candidate_trajs: Tensor,
        metric_features: Tensor,
        scene_token: Tensor,
        pair_token: Optional[Tensor] = None,
        pair_future_xy: Optional[Tensor] = None,
        pair_future_valid: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        scene_feature = self._scene_feature(scene_token, pair_token)
        traj_tokens = self._encode_trajectory(candidate_trajs)
        metric_tokens = self.metric_encoder(metric_features)
        pair_interaction_seq = self._pair_interaction_sequence(
            candidate_trajs=candidate_trajs,
            pair_future_xy=pair_future_xy,
            pair_future_valid=pair_future_valid,
        )
        pair_interaction_flat = pair_interaction_seq.reshape(candidate_trajs.shape[0], -1)
        interaction_tokens = self.interaction_encoder(pair_interaction_flat)
        direct_interaction_logits = self.direct_interaction_scorer(pair_interaction_flat).squeeze(-1)
        frame_tokens = self.frame_interaction_encoder(
            pair_interaction_seq.reshape(-1, self.pair_feature_dim)
        ).view(candidate_trajs.shape[0], self.ctrl_points, -1)
        valid_frame = pair_interaction_seq[..., -2] > 0.5
        valid_weight = valid_frame.float().unsqueeze(-1)
        frame_summary = (frame_tokens * valid_weight).sum(dim=1) / torch.clamp(
            valid_weight.sum(dim=1), min=1.0
        )
        interaction_tokens = interaction_tokens + frame_summary
        frame_logits = self.frame_risk_head(frame_tokens).squeeze(-1)
        masked_frame_logits = frame_logits.masked_fill(~valid_frame, -1e6)
        has_valid_frame = valid_frame.any(dim=-1)
        frame_interaction_logits = torch.where(
            has_valid_frame,
            torch.logsumexp(masked_frame_logits, dim=-1) - math.log(float(max(self.ctrl_points, 1))),
            torch.zeros_like(direct_interaction_logits),
        )

        fused = traj_tokens + metric_tokens + interaction_tokens + scene_feature.unsqueeze(0)
        attn_out, _ = self.set_attention(
            fused.unsqueeze(0),
            fused.unsqueeze(0),
            fused.unsqueeze(0),
            need_weights=False,
        )
        fused = self.token_norm(fused + attn_out.squeeze(0))
        scene_expand = scene_feature.unsqueeze(0).expand_as(fused)
        base_rank_logits = self.rank_head(torch.cat([fused, scene_expand], dim=-1)).squeeze(-1)
        risk_logits = base_rank_logits + direct_interaction_logits + frame_interaction_logits

        return {
            "scene_feature": scene_feature,
            "candidate_tokens": fused,
            "base_rank_logits": base_rank_logits,
            "direct_interaction_logits": direct_interaction_logits,
            "frame_interaction_logits": frame_interaction_logits,
            "risk_logits": risk_logits,
            "risk_prob": torch.sigmoid(risk_logits),
        }


class ResidualRefinementNetwork:
    """Apply bounded local edits to selected candidate trajectories.

    R3Head keeps the module names at the top level for checkpoint compatibility
    (`refine_context`, `refine_gru`, `refine_head`) while this class owns the
    refinement behavior.
    """

    def _init_residual_refiner(self, hidden_size: int) -> None:
        self.refine_context = nn.Sequential(
            MLP(hidden_size * 2, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.refine_pair_encoder = nn.Sequential(
            MLP(self.pair_feature_dim, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.refine_gru = nn.GRU(
            input_size=hidden_size * 2 + 1,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.refine_head = nn.Sequential(
            MLP(hidden_size, hidden_size),
            nn.Linear(hidden_size, 2),
        )
        nn.init.zeros_(self.refine_head[-1].weight)
        nn.init.zeros_(self.refine_head[-1].bias)

    def refine_candidates(
        self,
        base_trajs: Tensor,
        candidate_tokens: Tensor,
        scene_token: Tensor,
        pair_token: Optional[Tensor] = None,
        prefix_frames: int = 4,
        smooth_delta_passes: int = 1,
        max_residual_m: float = 3.0,
        pair_future_xy: Optional[Tensor] = None,
        pair_future_valid: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if base_trajs.numel() == 0:
            return {
                "refined_trajs": base_trajs,
                "residual_controls": base_trajs.new_zeros((0, self.ctrl_points, 2)),
                "learned_delta_xy": torch.zeros_like(base_trajs),
            }

        scene_feature = self._scene_feature(scene_token, pair_token)
        scene_expand = scene_feature.unsqueeze(0).expand(base_trajs.shape[0], -1)
        context = self.refine_context(torch.cat([candidate_tokens, scene_expand], dim=-1))

        time_feat = (
            torch.linspace(
                0.0,
                1.0,
                self.ctrl_points,
                device=base_trajs.device,
                dtype=base_trajs.dtype,
            )
            .view(1, self.ctrl_points, 1)
            .expand(base_trajs.shape[0], -1, -1)
        )
        pair_seq = self._pair_interaction_sequence(
            candidate_trajs=base_trajs,
            pair_future_xy=pair_future_xy,
            pair_future_valid=pair_future_valid,
        )
        pair_tokens = self.refine_pair_encoder(pair_seq.reshape(-1, self.pair_feature_dim)).view(
            base_trajs.shape[0],
            self.ctrl_points,
            -1,
        )
        gru_in = torch.cat(
            [
                context.unsqueeze(1).expand(-1, self.ctrl_points, -1),
                pair_tokens,
                time_feat,
            ],
            dim=-1,
        )
        gru_out, _ = self.refine_gru(gru_in)

        max_residual_m = max(float(max_residual_m), 0.0)
        residual_controls = torch.tanh(self.refine_head(gru_out)) * max_residual_m
        learned_refined = self.apply_residual_controls(
            base_trajs,
            residual_controls,
            prefix_frames=prefix_frames,
            smooth_delta_passes=smooth_delta_passes,
            max_residual_m=max_residual_m,
        )
        learned_delta_xy = learned_refined - base_trajs

        refined_trajs = base_trajs + learned_delta_xy
        final_delta = self._clip_delta_norm(refined_trajs - base_trajs, max_residual_m=max_residual_m)
        final_delta = self._smooth_delta_xy(final_delta, passes=smooth_delta_passes)
        final_delta = self._clip_delta_norm(final_delta, max_residual_m=max_residual_m)
        refined_trajs = base_trajs + final_delta

        return {
            "refined_trajs": refined_trajs,
            "residual_controls": residual_controls,
            "learned_delta_xy": learned_delta_xy,
        }

    def _smooth_delta_xy(self, delta_xy: Tensor, passes: int = 1) -> Tensor:
        passes = max(int(passes), 0)
        if passes <= 0 or delta_xy.shape[1] < 3:
            return delta_xy
        out = delta_xy
        for _ in range(passes):
            mid = 0.25 * out[:, :-2] + 0.50 * out[:, 1:-1] + 0.25 * out[:, 2:]
            out = torch.cat([out[:, :1], mid, out[:, -1:]], dim=1)
        return out

    def _clip_delta_norm(self, delta_xy: Tensor, max_residual_m: float) -> Tensor:
        max_residual_m = max(float(max_residual_m), 0.0)
        if max_residual_m <= 0.0:
            return torch.zeros_like(delta_xy)
        norm = torch.norm(delta_xy, dim=-1, keepdim=True).clamp(min=1e-6)
        return delta_xy * torch.clamp(max_residual_m / norm, max=1.0)

    def apply_residual_controls(
        self,
        base_trajs: Tensor,
        residual_controls: Tensor,
        prefix_frames: int = 2,
        smooth_delta_passes: int = 1,
        max_residual_m: float = 3.0,
    ) -> Tensor:
        horizon = base_trajs.shape[1]
        indices = self._control_indices(base_trajs)
        ctrl_base = base_trajs[:, indices]

        ctrl_diff = torch.zeros_like(ctrl_base)
        if ctrl_base.shape[1] > 1:
            ctrl_diff[:, 1:] = ctrl_base[:, 1:] - ctrl_base[:, :-1]
            ctrl_diff[:, 0] = ctrl_diff[:, 1]

        ctrl_yaw = torch.atan2(ctrl_diff[..., 1], ctrl_diff[..., 0] + 1e-6)
        tangent = torch.stack([torch.cos(ctrl_yaw), torch.sin(ctrl_yaw)], dim=-1)
        normal = torch.stack([-torch.sin(ctrl_yaw), torch.cos(ctrl_yaw)], dim=-1)
        ctrl_delta_xy = residual_controls[..., 0:1] * tangent + residual_controls[..., 1:2] * normal
        delta_xy = F.interpolate(
            ctrl_delta_xy.transpose(1, 2),
            size=horizon,
            mode="linear",
            align_corners=True,
        ).transpose(1, 2)
        delta_xy = self._smooth_delta_xy(delta_xy, passes=smooth_delta_passes)

        prefix_frames = max(0, min(int(prefix_frames), horizon))
        if prefix_frames > 0:
            prefix_ramp = torch.linspace(
                0.0, 1.0, steps=prefix_frames, device=base_trajs.device, dtype=base_trajs.dtype
            ).view(1, prefix_frames, 1)
            if prefix_frames < horizon:
                suffix = torch.ones(
                    (1, horizon - prefix_frames, 1), device=base_trajs.device, dtype=base_trajs.dtype
                )
                ramp = torch.cat([prefix_ramp, suffix], dim=1)
            else:
                ramp = prefix_ramp
            delta_xy = delta_xy * ramp

        delta_xy = self._clip_delta_norm(delta_xy, max_residual_m=max_residual_m)
        return base_trajs + delta_xy


class R3Head(RiskRankingNetwork, ResidualRefinementNetwork):
    """Learned risk ranking and top-K residual refinement."""

    def __init__(
        self,
        hidden_size: int,
        future_frame_num: int,
        metric_dim: int = 6,
        ctrl_stride: int = 5,
        num_attention_heads: int = 4,
    ):
        RiskRankingNetwork.__init__(
            self,
            hidden_size=hidden_size,
            future_frame_num=future_frame_num,
            metric_dim=metric_dim,
            ctrl_stride=ctrl_stride,
            num_attention_heads=num_attention_heads,
        )
        self._init_residual_refiner(hidden_size)
