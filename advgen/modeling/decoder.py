from argparse import Namespace
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor

from advgen.modeling.lib import PointSubGraph, CrossAttention, MLP
from advgen.modeling.r3_head import R3Head

import advgen.utils


class DecoderRes(nn.Module):
    def __init__(self, hidden_size, out_features=60):
        super(DecoderRes, self).__init__()
        self.mlp = MLP(hidden_size, hidden_size)
        self.fc = nn.Linear(hidden_size, out_features)

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.mlp(hidden_states)

        hidden_states = self.fc(hidden_states)

        return hidden_states


class DecoderResCat(nn.Module):
    def __init__(self, hidden_size, in_features, out_features=60):
        super(DecoderResCat, self).__init__()

        self.hidden_size = hidden_size

        self.in_features = in_features

        self.out_features = out_features

        self.mlp = MLP(in_features, hidden_size)

        self.fc = nn.Linear(hidden_size + in_features, out_features)

    def forward(self, hidden_states):
        hidden_states = torch.cat([hidden_states, self.mlp(hidden_states)], dim=-1)
        hidden_states = self.fc(hidden_states)
        return hidden_states


class Decoder(nn.Module):
    def __init__(self, args: Namespace):
        super(Decoder, self).__init__()

        self.args = args

        hidden_size = args.hidden_size

        self.future_frame_num = args.future_frame_num

        self.mode_num = args.mode_num

        # Retained for strict loading of the motion-prior checkpoint.
        self.decoder = DecoderRes(hidden_size, out_features=2)

        self.goals_2D_mlps = nn.Sequential(MLP(2, hidden_size), MLP(hidden_size), MLP(hidden_size))
        self.goals_2D_cross_attention = CrossAttention(hidden_size)
        self.attack_pair_context_encoder = nn.Sequential(
            MLP(10, hidden_size),
            MLP(hidden_size, hidden_size),
        )
        self.r3_head = R3Head(
            hidden_size=hidden_size,
            future_frame_num=self.future_frame_num,
            metric_dim=int(getattr(args, "r3_metric_dim", 6)),
            ctrl_stride=int(getattr(args, "r3_ctrl_stride", 5)),
        )
        self.goals_2D_point_sub_graph = PointSubGraph(hidden_size)
        self.goals_2D_decoder = DecoderResCat(hidden_size, hidden_size * 4, out_features=1)
        self.tnt_cross_attention = CrossAttention(hidden_size)
        self.tnt_decoder = DecoderResCat(hidden_size, hidden_size * 3, out_features=self.future_frame_num * 2)

    def is_attack_branch(self, mapping_i: Dict) -> bool:
        return mapping_i["attack_role_id"] == 1

    def encode_pair_future_context(self, mapping_i: Dict, device):
        if not self.is_attack_branch(mapping_i):
            return None
        if "pair_future_xy" not in mapping_i or "pair_future_valid" not in mapping_i:
            return None

        pair_future_xy = torch.tensor(mapping_i["pair_future_xy"], device=device, dtype=torch.float)
        pair_future_valid = (
            torch.tensor(mapping_i["pair_future_valid"], device=device, dtype=torch.float) > 0.5
        )
        if pair_future_valid.sum() < 2:
            return None

        future_xy = pair_future_xy[pair_future_valid]
        time_idx = torch.arange(future_xy.shape[0], device=device, dtype=torch.float)
        time_w = torch.pow(torch.full_like(time_idx, 0.97), time_idx)
        mean_xy = (future_xy * time_w.unsqueeze(-1)).sum(dim=0) / torch.clamp(time_w.sum(), min=1e-6)

        start_xy = future_xy[0]
        mid_xy = future_xy[len(future_xy) // 2]
        end_xy = future_xy[-1]
        disp_xy = end_xy - start_xy

        pair_feat = torch.cat([start_xy, mid_xy, end_xy, mean_xy, disp_xy], dim=-1)
        pair_hidden = self.attack_pair_context_encoder(pair_feat.unsqueeze(0)).squeeze(0)
        return pair_hidden

    @staticmethod
    def build_r3_metric_tensor(base_log_scores: Tensor):
        # Four reserved channels preserve the six-dimensional checkpoint input.
        log_score = base_log_scores.float()
        log_score = log_score - log_score.mean()
        log_score = log_score / torch.clamp(log_score.std(unbiased=False), min=1e-3)
        rank_prior = torch.linspace(
            1.0,
            0.0,
            steps=base_log_scores.shape[0],
            device=base_log_scores.device,
            dtype=base_log_scores.dtype,
        )
        zeros = torch.zeros_like(log_score)
        return torch.stack(
            [
                log_score,
                rank_prior,
                zeros,
                zeros,
                zeros,
                zeros,
            ],
            dim=-1,
        )

    def run_r3_head(
        self,
        i: int,
        mapping_i: Dict,
        candidate_trajs: Tensor,
        base_log_scores: Tensor,
        hidden_states: Tensor,
        device,
    ):
        if candidate_trajs.numel() == 0:
            return None
        if not self.is_attack_branch(mapping_i):
            return None
        if "pair_future_xy" not in mapping_i or "pair_future_valid" not in mapping_i:
            return None

        pair_future_xy = torch.tensor(mapping_i["pair_future_xy"], device=device, dtype=torch.float)
        pair_future_valid = torch.tensor(mapping_i["pair_future_valid"], device=device, dtype=torch.float)
        args = self.args
        metric_tensor = self.build_r3_metric_tensor(base_log_scores)
        scene_token = hidden_states[i, 0, :]
        pair_token = self.encode_pair_future_context(mapping_i, device)
        rank_outputs = self.r3_head.score_candidates(
            candidate_trajs=candidate_trajs,
            metric_features=metric_tensor,
            scene_token=scene_token,
            pair_token=pair_token,
            pair_future_xy=pair_future_xy,
            pair_future_valid=pair_future_valid,
        )
        # Refine the four highest-risk modes, then score them again.
        topk_idx = torch.topk(rank_outputs["risk_logits"], k=4, dim=0).indices
        topk_base_trajs = candidate_trajs[topk_idx]
        refine_outputs = self.r3_head.refine_candidates(
            base_trajs=topk_base_trajs,
            candidate_tokens=rank_outputs["candidate_tokens"][topk_idx],
            scene_token=scene_token,
            pair_token=pair_token,
            prefix_frames=int(getattr(args, "r3_refine_prefix_frames", 4)),
            smooth_delta_passes=int(getattr(args, "r3_delta_smooth_passes", 1)),
            max_residual_m=float(getattr(args, "r3_max_residual_m", 3.0)),
            pair_future_xy=pair_future_xy,
            pair_future_valid=pair_future_valid,
        )

        refined_rank_outputs = self.r3_head.score_candidates(
            candidate_trajs=refine_outputs["refined_trajs"],
            metric_features=self.build_r3_metric_tensor(base_log_scores[topk_idx]),
            scene_token=scene_token,
            pair_token=pair_token,
            pair_future_xy=pair_future_xy,
            pair_future_valid=pair_future_valid,
        )

        return (
            topk_idx,
            refine_outputs["refined_trajs"],
            rank_outputs["risk_logits"],
            refined_rank_outputs["risk_logits"],
        )

    def candidates(self, i, item, inputs, inputs_lengths, hidden_states, raster, device):
        goals = item["goals_2D"]
        tensor = torch.tensor(goals, device=device, dtype=torch.float)
        scores = self.get_scores(tensor, inputs, hidden_states, inputs_lengths, raster, i)
        advgen.utils.select_goals_by_NMS(
            item,
            goals,
            np.array(scores.tolist()),
            self.args.nms_threshold,
            item["speed"],
            mode_num=self.mode_num,
        )

        targets_feature = self.goals_2D_mlps(
            torch.tensor(item["pred_goals"], dtype=torch.float, device=device)
        )
        hidden_attention = self.tnt_cross_attention(
            targets_feature.unsqueeze(0), inputs[i][: inputs_lengths[i]].unsqueeze(0)
        ).squeeze(0)
        predict_trajs = self.tnt_decoder(
            torch.cat(
                [
                    hidden_states[i, 0, :].unsqueeze(0).expand(len(targets_feature), -1),
                    targets_feature,
                    hidden_attention,
                ],
                dim=-1,
            )
        ).view([self.mode_num, self.future_frame_num, 2])
        prior = torch.tensor(item["pred_probs"], device=device, dtype=torch.float)
        return predict_trajs, prior

    def forward(self, mapping, inputs, inputs_lengths, hidden_states, raster, device):
        trajectories = []
        for i, item in enumerate(mapping):
            bank, prior = self.candidates(i, item, inputs, inputs_lengths, hidden_states, raster, device)
            if self.is_attack_branch(item):
                outputs = self.run_r3_head(i, item, bank, prior, hidden_states, device)
                if outputs is None:
                    raise ValueError("Missing pair context")
                topk, edits, final_score, edited_scores = outputs
                # Replace only edited modes. The other 28 keep their original scores.
                bank[topk] = edits
                final_score[topk] = edited_scores
                order = torch.argsort(final_score, descending=True)
                predict_trajs = bank[order].cpu().numpy()
                item["ranked"] = True
            else:
                predict_trajs = bank.cpu().numpy().astype(float)
            for traj in predict_trajs:
                traj[:] = item["normalizer"](traj, reverse=True)
            trajectories.append(predict_trajs)
        return np.array(trajectories)

    def get_scores(self, goals_2D_tensor, inputs, hidden_states, inputs_lengths, raster, i):
        goals_2D_hidden = self.goals_2D_point_sub_graph(
            goals_2D_tensor.unsqueeze(0), hidden_states[i, 0:1, :]
        ).squeeze(0)
        goals_2D_hidden_attention = self.goals_2D_cross_attention(
            goals_2D_hidden.unsqueeze(0), inputs[i][: inputs_lengths[i]].unsqueeze(0)
        ).squeeze(0)

        shared_states = hidden_states[i, 0, :].unsqueeze(0).expand(goals_2D_hidden.shape)
        goals_decoder = self.goals_2D_decoder
        raster_hidden = raster[i].reshape(-1, self.args.hidden_size)
        assert len(goals_2D_hidden) == len(raster_hidden), (len(goals_2D_hidden), len(raster_hidden))
        raw_scores = goals_decoder(
            torch.cat([shared_states, goals_2D_hidden, goals_2D_hidden_attention, raster_hidden], dim=-1)
        ).squeeze(-1)
        scores = F.log_softmax(raw_scores, dim=-1)
        return scores
