"""Simulation risk gate using traffic trajectories and ego lane deviation."""

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from .interactions import (
    build_ego_route_corridor,
    build_object_future_path,
    compute_interaction_terms,
    compute_pair_metrics,
    list_interaction_objects,
)


def read_lateral_dist(env) -> float:
    try:
        return float(env.observations[env.DEFAULT_AGENT].lateral_dist)
    except Exception:
        return 0.0


def read_speed_mps(env) -> float:
    try:
        return float(env.vehicle.speed_km_h) / 3.6
    except Exception:
        return 0.0


class SceneRiskRouter:
    def __init__(self):
        self.args = SimpleNamespace(
            interaction_distance_threshold=12.0,
            near_miss_distance_threshold=5.0,
            critical_ttc_threshold=2.5,
            gate_closing_speed_scale=6.0,
            gate_min_threshold=0.02,
            gate_sharpness=1.2,
            router_lane_safe_margin=1.4,
            router_lane_danger_margin=3.2,
            router_lane_speed_ref=8.0,
            router_ema_alpha=0.72,
        )
        self.ema_gate = 0.0

    def _collect_threats(self, env: Any) -> List[Dict[str, Any]]:
        ego_vehicle = getattr(env, "vehicle", None)
        if ego_vehicle is None:
            return []

        ego_route_xy = build_ego_route_corridor(env)
        candidates = []
        for name, obj in list_interaction_objects(env):
            pair_metrics = compute_pair_metrics(ego_vehicle, obj)
            if pair_metrics is None:
                continue
            terms = compute_interaction_terms(
                pair_metrics=pair_metrics,
                interaction_distance_threshold=self.args.interaction_distance_threshold,
                near_miss_distance_threshold=self.args.near_miss_distance_threshold,
                critical_ttc_threshold=self.args.critical_ttc_threshold,
                gate_closing_speed_scale=self.args.gate_closing_speed_scale,
                gate_min_threshold=self.args.gate_min_threshold,
                gate_sharpness=self.args.gate_sharpness,
                object_future_xy=build_object_future_path(env, name, obj),
                ego_route_xy=ego_route_xy,
            )
            score = float(terms["threat_score"])
            candidates.append(dict(name=name, pair_metrics=pair_metrics, terms=terms, score=score))
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates

    def _lane_gate(self, lateral_abs: float, speed_mps: float) -> float:
        lane_safe_margin = float(self.args.router_lane_safe_margin)
        lane_danger_margin = max(float(self.args.router_lane_danger_margin), lane_safe_margin + 1e-3)
        lane_base = float(
            np.clip(
                (lateral_abs - lane_safe_margin) / (lane_danger_margin - lane_safe_margin),
                0.0,
                1.0,
            )
        )
        speed_weight = float(
            np.clip(speed_mps / max(float(self.args.router_lane_speed_ref), 1e-6), 0.0, 1.25)
        )
        return float(np.clip(lane_base * (0.35 + 0.65 * speed_weight), 0.0, 1.0))

    def observe(self, env):
        threats = self._collect_threats(env)
        interaction = float(threats[0]["terms"]["policy_gate"]) if threats else 0.0
        lane = self._lane_gate(abs(read_lateral_dist(env)), read_speed_mps(env))
        raw_gate = float(np.clip(max(interaction, lane), 0.0, 1.0))
        alpha = self.args.router_ema_alpha
        self.ema_gate = alpha * self.ema_gate + (1.0 - alpha) * raw_gate
        return float(np.clip(self.ema_gate, 0.0, 1.0))
