import math

import numpy as np


MAX_INTERACTION_CLOSING_SPEED = 45.0
TTC_DISTANCE_GATE_SCALE = 1.5
MIN_PREDICTIVE_TIME_HORIZON = 4.0
MIN_PREDICTIVE_DISTANCE_THRESHOLD = 6.0
PREDICTIVE_TIME_SCALE = 1.6
PREDICTIVE_DISTANCE_SCALE = 1.6
PREDICTIVE_CONTEXT_SCALE = 2.5
LOOKAHEAD_HORIZON_STEPS = 20
LOOKAHEAD_DT = 0.1
MIN_ROUTE_LOOKAHEAD_DISTANCE = 12.0
MAX_ROUTE_LOOKAHEAD_DISTANCE = 35.0
PATH_CONFLICT_DISTANCE_SCALE = 1.35
MIN_PATH_CONFLICT_DISTANCE = 4.5
PATH_CONFLICT_CONTEXT_SCALE = 2.5


def list_interaction_objects(env):
    try:
        objects = env.engine.get_objects()
    except Exception:
        return []
    if not isinstance(objects, dict):
        return []

    ego_vehicle = getattr(env, "vehicle", None)
    ego_name = getattr(ego_vehicle, "name", None)
    candidates = []
    for name, obj in objects.items():
        if obj is None or obj is ego_vehicle or name == ego_name:
            continue
        if not hasattr(obj, "position") or not hasattr(obj, "velocity"):
            continue
        candidates.append((name, obj))
    return candidates


def compute_pair_metrics(ego_vehicle, other_vehicle):
    if ego_vehicle is None or other_vehicle is None:
        return None

    ego_pos = np.asarray(ego_vehicle.position[:2], dtype=np.float32)
    other_pos = np.asarray(other_vehicle.position[:2], dtype=np.float32)
    if not np.all(np.isfinite(ego_pos)) or not np.all(np.isfinite(other_pos)):
        return None
    rel_pos = other_pos - ego_pos
    distance = float(np.linalg.norm(rel_pos))

    ego_vel = np.asarray(ego_vehicle.velocity[:2], dtype=np.float32)
    other_vel = np.asarray(other_vehicle.velocity[:2], dtype=np.float32)
    if not np.all(np.isfinite(ego_vel)) or not np.all(np.isfinite(other_vel)):
        return None
    rel_vel = other_vel - ego_vel
    relative_speed = float(np.linalg.norm(rel_vel))
    if not math.isfinite(relative_speed):
        relative_speed = 0.0
    relative_speed_sq = float(np.dot(rel_vel, rel_vel))
    if not math.isfinite(relative_speed_sq):
        relative_speed_sq = 0.0

    if distance > 1e-6:
        raw_closing_speed = float(-np.dot(rel_pos, rel_vel) / distance)
    else:
        raw_closing_speed = 0.0

    closing_speed_cap = min(max(relative_speed, 0.0), MAX_INTERACTION_CLOSING_SPEED)
    closing_speed = float(np.clip(raw_closing_speed, 0.0, closing_speed_cap))

    if closing_speed > 1e-6:
        ttc = distance / closing_speed
    else:
        ttc = math.inf

    if relative_speed_sq > 1e-6:
        tcpa = float(max(-np.dot(rel_pos, rel_vel) / relative_speed_sq, 0.0))
        projected_min_distance = float(np.linalg.norm(rel_pos + tcpa * rel_vel))
    else:
        tcpa = math.inf
        projected_min_distance = float(distance)

    return dict(
        pair_distance=float(distance),
        closing_speed=float(closing_speed),
        relative_speed=float(relative_speed),
        ttc=float(ttc) if math.isfinite(ttc) else math.inf,
        tcpa=float(tcpa) if math.isfinite(tcpa) else math.inf,
        projected_min_distance=float(projected_min_distance),
    )


def _safe_xy(value):
    arr = np.asarray(value[:2], dtype=np.float32)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        return None
    return arr


def build_ego_route_corridor(env, horizon_steps=LOOKAHEAD_HORIZON_STEPS):
    ego_vehicle = getattr(env, "vehicle", None)
    if ego_vehicle is None:
        return None
    try:
        route = ego_vehicle.navigation.reference_trajectory
        current_long, _ = route.local_coordinates(ego_vehicle.position)
        current_long = float(np.clip(current_long, 0.0, max(float(route.length), 0.0)))
        speed = float(np.linalg.norm(np.asarray(ego_vehicle.velocity[:2], dtype=np.float32)))
        route_window = float(
            np.clip(
                max(speed * LOOKAHEAD_DT * max(int(horizon_steps), 1) * 1.4, MIN_ROUTE_LOOKAHEAD_DISTANCE),
                MIN_ROUTE_LOOKAHEAD_DISTANCE,
                MAX_ROUTE_LOOKAHEAD_DISTANCE,
            )
        )
        if horizon_steps <= 1:
            samples = [route.position(current_long, 0.0)]
        else:
            samples = [
                route.position(
                    min(current_long + route_window * idx / float(horizon_steps - 1), float(route.length)),
                    0.0,
                )
                for idx in range(horizon_steps)
            ]
        points = np.asarray(samples, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] < 2:
            return None
        return points[:, :2]
    except Exception:
        return None


def _future_points_from_lane_path(lane, current_xy, speed_mps, horizon_steps=LOOKAHEAD_HORIZON_STEPS):
    if lane is None or current_xy is None:
        return None
    try:
        current_long, _ = lane.local_coordinates(current_xy)
        current_long = float(np.clip(current_long, 0.0, max(float(lane.length), 0.0)))
        route_window = float(
            np.clip(
                max(
                    float(speed_mps) * LOOKAHEAD_DT * max(int(horizon_steps), 1) * 1.3,
                    MIN_ROUTE_LOOKAHEAD_DISTANCE,
                ),
                MIN_ROUTE_LOOKAHEAD_DISTANCE,
                MAX_ROUTE_LOOKAHEAD_DISTANCE,
            )
        )
        if horizon_steps <= 1:
            samples = [lane.position(current_long, 0.0)]
        else:
            samples = [
                lane.position(
                    min(current_long + route_window * idx / float(horizon_steps - 1), float(lane.length)), 0.0
                )
                for idx in range(horizon_steps)
            ]
        points = np.asarray(samples, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] < 2:
            return None
        return points[:, :2]
    except Exception:
        return None


def build_object_future_path(env, name, other_vehicle, horizon_steps=LOOKAHEAD_HORIZON_STEPS):
    """Use the simulated or replayed path if available, then fall back to motion estimates."""
    current_xy = _safe_xy(getattr(other_vehicle, "position", None))
    if current_xy is None:
        return None

    traffic_manager = getattr(getattr(env, "engine", None), "traffic_manager", None)
    if traffic_manager is not None and str(name) == str(getattr(traffic_manager, "adv_name", "")):
        adv_traj = list(getattr(traffic_manager, "adv_traj", []) or [])
        points = [current_xy]
        for sample in adv_traj[: max(int(horizon_steps) - 1, 0)]:
            future_xy = _safe_xy(sample)
            if future_xy is None:
                break
            points.append(future_xy)
        if len(points) >= 2:
            return np.asarray(points, dtype=np.float32)

    try:
        policy = env.engine.get_policy(name)
    except Exception:
        policy = None

    if policy is not None and hasattr(policy, "traj_info"):
        start_index = int(getattr(policy, "episode_step", getattr(env, "episode_step", 0)))
        traj_info = getattr(policy, "traj_info", []) or []
        points = [current_xy]
        for idx in range(
            max(start_index, 0), min(start_index + max(int(horizon_steps) - 1, 0), len(traj_info))
        ):
            info = traj_info[idx]
            if info is None or not bool(info.get("valid", False)):
                continue
            future_xy = _safe_xy(info.get("position"))
            if future_xy is None:
                continue
            points.append(future_xy)
        if len(points) >= 2:
            return np.asarray(points, dtype=np.float32)

    speed_mps = float(
        np.linalg.norm(np.asarray(getattr(other_vehicle, "velocity", [0.0, 0.0])[:2], dtype=np.float32))
    )
    if policy is not None:
        lane = getattr(policy, "traj_to_follow", None)
        if lane is None:
            lane = getattr(policy, "routing_target_lane", None)
        future_path = _future_points_from_lane_path(lane, current_xy, speed_mps, horizon_steps=horizon_steps)
        if future_path is not None:
            return future_path

    velocity_xy = _safe_xy(getattr(other_vehicle, "velocity", None))
    if velocity_xy is None:
        return None
    steps = np.arange(max(int(horizon_steps), 1), dtype=np.float32).reshape(-1, 1)
    return current_xy.reshape(1, 2) + steps * LOOKAHEAD_DT * velocity_xy.reshape(1, 2)


def compute_path_conflict_terms(
    pair_distance,
    relative_speed,
    object_future_xy,
    ego_route_xy,
    near_miss_distance_threshold,
    interaction_distance_threshold,
    gate_closing_speed_scale,
):
    if object_future_xy is None or ego_route_xy is None:
        return dict(
            path_conflict_distance=-1.0,
            path_conflict_time_weight=0.0,
            path_conflict_distance_weight=0.0,
            path_conflict_context_weight=0.0,
            path_conflict_gate=0.0,
        )
    object_future_xy = np.asarray(object_future_xy, dtype=np.float32)
    ego_route_xy = np.asarray(ego_route_xy, dtype=np.float32)
    if (
        object_future_xy.ndim != 2
        or ego_route_xy.ndim != 2
        or len(object_future_xy) == 0
        or len(ego_route_xy) == 0
    ):
        return dict(
            path_conflict_distance=-1.0,
            path_conflict_time_weight=0.0,
            path_conflict_distance_weight=0.0,
            path_conflict_context_weight=0.0,
            path_conflict_gate=0.0,
        )

    diff = object_future_xy[:, None, :] - ego_route_xy[None, :, :]
    dist_matrix = np.linalg.norm(diff, axis=-1)
    min_route_dist_by_step = np.min(dist_matrix, axis=1)
    path_conflict_distance = float(np.min(min_route_dist_by_step))
    first_conflict_step = int(np.argmin(min_route_dist_by_step))
    current_route_distance = float(min_route_dist_by_step[0])
    closest_route_idx = int(np.argmin(dist_matrix[first_conflict_step]))

    path_conflict_threshold = max(
        float(near_miss_distance_threshold) * PATH_CONFLICT_DISTANCE_SCALE,
        MIN_PATH_CONFLICT_DISTANCE,
    )
    path_context_distance = max(
        float(interaction_distance_threshold) * PATH_CONFLICT_CONTEXT_SCALE,
        path_conflict_threshold + 1.0,
    )
    distance_weight = float(
        np.clip(
            (path_conflict_threshold - path_conflict_distance) / max(path_conflict_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    time_weight = float(
        np.clip(
            (len(object_future_xy) - 1 - first_conflict_step) / max(len(object_future_xy) - 1, 1),
            0.0,
            1.0,
        )
    )
    context_weight = float(
        np.clip(
            (path_context_distance - float(pair_distance)) / max(path_context_distance, 1e-6),
            0.0,
            1.0,
        )
    )
    route_intrusion_gain = float(
        np.clip(
            (current_route_distance - path_conflict_distance) / max(path_conflict_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    speed_weight = float(
        np.clip(float(relative_speed) / max(float(gate_closing_speed_scale) * 2.0, 1e-6), 0.0, 1.0)
    )

    def _segment_heading(points, index):
        if len(points) <= 1:
            return None
        left = int(np.clip(index, 0, len(points) - 2))
        right = left + 1
        delta = points[right] - points[left]
        if np.linalg.norm(delta) <= 1e-6:
            return None
        return float(math.atan2(float(delta[1]), float(delta[0])))

    object_heading = _segment_heading(object_future_xy, first_conflict_step)
    route_heading = _segment_heading(ego_route_xy, closest_route_idx)
    angle_weight = 0.0
    if object_heading is not None and route_heading is not None:
        heading_delta = abs(
            math.atan2(math.sin(object_heading - route_heading), math.cos(object_heading - route_heading))
        )
        angle_weight = float(np.clip((heading_delta - math.radians(12.0)) / math.radians(45.0), 0.0, 1.0))

    path_conflict_gate = float(
        distance_weight
        * (0.30 + 0.70 * time_weight)
        * (0.20 + 0.80 * route_intrusion_gain)
        * (0.20 + 0.80 * angle_weight)
        * (0.30 + 0.70 * max(speed_weight, context_weight))
    )
    return dict(
        path_conflict_distance=path_conflict_distance,
        current_route_distance=current_route_distance,
        path_conflict_time_weight=time_weight,
        path_conflict_distance_weight=distance_weight,
        path_conflict_context_weight=context_weight,
        path_conflict_route_intrusion_gain=route_intrusion_gain,
        path_conflict_angle_weight=angle_weight,
        path_conflict_gate=path_conflict_gate,
    )


def compute_interaction_terms(
    pair_metrics,
    interaction_distance_threshold,
    near_miss_distance_threshold,
    critical_ttc_threshold,
    gate_closing_speed_scale=8.0,
    gate_min_threshold=0.05,
    gate_sharpness=1.5,
    object_future_xy=None,
    ego_route_xy=None,
):
    pair_distance = float(pair_metrics["pair_distance"])
    ttc = float(pair_metrics["ttc"])
    closing_speed = float(pair_metrics.get("closing_speed", 0.0))
    relative_speed = float(pair_metrics.get("relative_speed", closing_speed))
    tcpa = float(pair_metrics.get("tcpa", math.inf))
    projected_min_distance = float(pair_metrics.get("projected_min_distance", pair_distance))

    predictive_time_horizon = max(
        float(critical_ttc_threshold) * PREDICTIVE_TIME_SCALE,
        MIN_PREDICTIVE_TIME_HORIZON,
    )
    predictive_distance_threshold = max(
        float(near_miss_distance_threshold) * PREDICTIVE_DISTANCE_SCALE,
        float(critical_ttc_threshold) * 2.0,
        MIN_PREDICTIVE_DISTANCE_THRESHOLD,
    )
    predictive_context_distance = max(
        float(interaction_distance_threshold) * PREDICTIVE_CONTEXT_SCALE,
        predictive_distance_threshold + 1.0,
    )

    interaction_weight = float(
        np.clip(
            (float(interaction_distance_threshold) - pair_distance)
            / max(float(interaction_distance_threshold), 1e-6),
            0.0,
            1.0,
        )
    )
    unsafe_weight = float(
        np.clip(
            (float(near_miss_distance_threshold) - pair_distance)
            / max(float(near_miss_distance_threshold), 1e-6),
            0.0,
            1.0,
        )
    )
    critical_weight = 0.0
    if ttc > 0.0:
        critical_weight = float(
            np.clip(
                (float(critical_ttc_threshold) - ttc) / max(float(critical_ttc_threshold), 1e-6),
                0.0,
                1.0,
            )
        )

    closing_speed_weight = float(
        np.clip(closing_speed / max(float(gate_closing_speed_scale), 1e-6), 0.0, 1.0)
    )
    relative_speed_weight = float(
        np.clip(relative_speed / max(float(gate_closing_speed_scale) * 2.0, 1e-6), 0.0, 1.0)
    )
    proximity_gate = max(
        unsafe_weight,
        interaction_weight * (0.20 + 0.80 * max(closing_speed_weight, 0.60 * relative_speed_weight)),
    )

    predictive_time_weight = 0.0
    if tcpa >= 0.0 and math.isfinite(tcpa):
        predictive_time_weight = float(
            np.clip(
                (predictive_time_horizon - tcpa) / max(predictive_time_horizon, 1e-6),
                0.0,
                1.0,
            )
        )
    predictive_distance_weight = float(
        np.clip(
            (predictive_distance_threshold - projected_min_distance)
            / max(predictive_distance_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    predictive_context_weight = float(
        np.clip(
            (predictive_context_distance - pair_distance) / max(predictive_context_distance, 1e-6),
            0.0,
            1.0,
        )
    )
    approach_gain = float(
        np.clip(
            (pair_distance - projected_min_distance) / max(predictive_distance_threshold, 1e-6),
            0.0,
            1.0,
        )
    )
    predictive_gate = float(
        predictive_distance_weight
        * (0.30 + 0.70 * predictive_time_weight)
        * (0.25 + 0.75 * approach_gain)
        * (0.35 + 0.65 * max(relative_speed_weight, predictive_context_weight))
    )

    path_conflict_terms = compute_path_conflict_terms(
        pair_distance=pair_distance,
        relative_speed=relative_speed,
        object_future_xy=object_future_xy,
        ego_route_xy=ego_route_xy,
        near_miss_distance_threshold=near_miss_distance_threshold,
        interaction_distance_threshold=interaction_distance_threshold,
        gate_closing_speed_scale=gate_closing_speed_scale,
    )
    path_conflict_gate = float(path_conflict_terms["path_conflict_gate"])

    raw_gate = float(max(critical_weight, proximity_gate, predictive_gate, path_conflict_gate))
    if raw_gate <= gate_min_threshold:
        policy_gate = 0.0
    else:
        normalized_gate = (raw_gate - gate_min_threshold) / max(1.0 - gate_min_threshold, 1e-6)
        policy_gate = float(np.clip(normalized_gate, 0.0, 1.0) ** max(float(gate_sharpness), 1.0))

    threat_score = float(
        1.50 * max(predictive_gate, path_conflict_gate)
        + 1.15 * critical_weight
        + 0.85 * unsafe_weight
        + 0.55 * interaction_weight * (0.35 + 0.65 * max(closing_speed_weight, relative_speed_weight))
    )
    return dict(
        pair_distance=pair_distance,
        closing_speed=closing_speed,
        relative_speed=relative_speed,
        ttc=ttc if math.isfinite(ttc) else -1.0,
        tcpa=tcpa if math.isfinite(tcpa) else -1.0,
        projected_min_distance=projected_min_distance,
        interaction_weight=interaction_weight,
        unsafe_weight=unsafe_weight,
        critical_weight=critical_weight,
        closing_speed_weight=closing_speed_weight,
        relative_speed_weight=relative_speed_weight,
        predictive_time_weight=predictive_time_weight,
        predictive_distance_weight=predictive_distance_weight,
        predictive_context_weight=predictive_context_weight,
        approach_gain=approach_gain,
        predictive_gate=predictive_gate,
        path_conflict_distance=float(path_conflict_terms["path_conflict_distance"]),
        current_route_distance=float(path_conflict_terms["current_route_distance"]),
        path_conflict_time_weight=float(path_conflict_terms["path_conflict_time_weight"]),
        path_conflict_distance_weight=float(path_conflict_terms["path_conflict_distance_weight"]),
        path_conflict_context_weight=float(path_conflict_terms["path_conflict_context_weight"]),
        path_conflict_route_intrusion_gain=float(path_conflict_terms["path_conflict_route_intrusion_gain"]),
        path_conflict_angle_weight=float(path_conflict_terms["path_conflict_angle_weight"]),
        path_conflict_gate=path_conflict_gate,
        policy_gate=policy_gate,
        threat_score=threat_score,
    )
