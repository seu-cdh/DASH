"""Closed-loop evaluation of learned trajectory generation."""

from __future__ import annotations

import math
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from advgen.adv_generator import AdvGenerator
from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
from metadrive.policy.replay_policy import ReplayEgoCarPolicy
from metadrive.utils.error_class import NavigationError


def make_env(data_dir, scenario_count) -> WaymoEnv:
    env_config = dict(
        data_directory=str(data_dir),
        start_scenario_index=0,
        num_scenarios=int(scenario_count),
        sequential_seed=True,
        force_reuse_object_name=True,
        horizon=80,
        agent_policy=ReplayEgoCarPolicy,
        reactive_traffic=False,
        no_traffic=False,
        use_render=False,
        show_interface=False,
        show_fps=False,
        interface_panel=[],
        out_of_route_done=False,
        crash_vehicle_done=False,
        relax_out_of_road_done=True,
    )
    return WaymoEnv(env_config)


def get_adv_object(env: WaymoEnv, adv_name: str) -> Any:
    if not adv_name:
        return None
    try:
        return env.engine.get_objects([adv_name]).get(adv_name)
    except Exception:
        return None


def object_position(obj: Any) -> Optional[np.ndarray]:
    if obj is None:
        return None
    if hasattr(obj, "position"):
        return np.asarray(obj.position, dtype=float)[:2]
    return None


def object_velocity(obj: Any) -> Optional[np.ndarray]:
    if obj is None:
        return None
    if hasattr(obj, "velocity"):
        value = obj.velocity
        if isinstance(value, (int, float)):
            heading = float(getattr(obj, "heading_theta", 0.0))
            return np.asarray([math.cos(heading) * value, math.sin(heading) * value], dtype=float)
        return np.asarray(value, dtype=float)[:2]
    if hasattr(obj, "speed"):
        speed = float(obj.speed)
        heading = float(getattr(obj, "heading_theta", 0.0))
        return np.asarray([math.cos(heading) * speed, math.sin(heading) * speed], dtype=float)
    return None


def ego_crashed(env: WaymoEnv) -> bool:
    vehicle = getattr(env, "vehicle", None)
    if vehicle is None:
        return False
    flags = [
        "ego_crash_flag",
        "crash_vehicle",
        "crash_object",
        "crash_human",
    ]
    return any(bool(getattr(vehicle, flag, False)) for flag in flags)


def clear_vehicle_crash_flags(vehicle: Any) -> None:
    if vehicle is None:
        return
    for flag in (
        "ego_crash_flag",
        "crash_vehicle",
        "crash_object",
        "crash_human",
        "crash_building",
        "out_of_road",
    ):
        if hasattr(vehicle, flag):
            try:
                setattr(vehicle, flag, False)
            except Exception:
                pass


def clear_env_crash_flags(env: WaymoEnv) -> None:
    clear_vehicle_crash_flags(getattr(env, "vehicle", None))


def step_env(env: WaymoEnv, action: Sequence[float]) -> Tuple[Any, float, bool, Dict[str, Any]]:
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, float(reward), bool(terminated or truncated), info
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, float(reward), bool(done), info
    raise RuntimeError(f"Unexpected env.step return length: {len(result)}")


def compute_ttc(ego_pos: np.ndarray, ego_vel: np.ndarray, adv_pos: np.ndarray, adv_vel: np.ndarray) -> float:
    rel_pos = adv_pos - ego_pos
    dist = float(np.linalg.norm(rel_pos))
    if dist < 1e-6:
        return 0.0
    rel_vel = adv_vel - ego_vel
    closing_speed = -float(np.dot(rel_pos, rel_vel)) / dist
    if closing_speed <= 1e-6:
        return float("inf")
    return dist / closing_speed


def valid_track_xy(track: Dict[str, Any], length: int = 91) -> Optional[np.ndarray]:
    state = track.get("state", {})
    position = np.asarray(state.get("position", []), dtype=float)
    valid = np.asarray(state.get("valid", []), dtype=bool)
    if position.ndim != 2 or position.shape[1] < 2 or valid.ndim != 1:
        return None
    size = min(len(position), len(valid), int(length))
    if size <= 1:
        return None
    xy = position[:size, :2].astype(float)
    mask = valid[:size] & np.isfinite(xy).all(axis=1)
    if int(np.sum(mask)) < 2:
        return None
    if not np.all(mask):
        frame = np.arange(size)
        for dim in range(2):
            xy[:, dim] = np.interp(frame, frame[mask], xy[mask, dim])
    if size < length:
        xy = np.concatenate([xy, np.repeat(xy[-1:, :], int(length) - size, axis=0)], axis=0)
    return xy[:length]


def original_future_xy(
    scenario: Dict[str, Any],
    track_id: str,
    observe_length: int = 11,
    horizon: int = 80,
) -> Optional[np.ndarray]:
    track = scenario.get("tracks", {}).get(str(track_id))
    if track is None:
        return None
    xy = valid_track_xy(track, length=int(observe_length) + int(horizon))
    if xy is None:
        return None
    return xy[int(observe_length) : int(observe_length) + int(horizon), :2]


def _map_points_from_features(
    scenario: Optional[Dict[str, Any]],
    type_prefixes: Sequence[str],
    sample_stride: int = 5,
) -> Dict[str, np.ndarray]:
    if not scenario:
        return {}
    points: List[np.ndarray] = []
    widths: List[np.ndarray] = []
    stride = max(int(sample_stride), 1)
    for feature in scenario.get("map_features", {}).values():
        feature_type = str(feature.get("type", ""))
        if not any(feature_type.startswith(prefix) for prefix in type_prefixes):
            continue
        polyline = np.asarray(feature.get("polyline", []), dtype=float)
        if polyline.ndim != 2 or polyline.shape[1] < 2 or len(polyline) == 0:
            continue
        selected = polyline[::stride, :2]
        points.append(selected)
        raw_width = np.asarray(feature.get("width", []), dtype=float)
        if raw_width.ndim == 2 and len(raw_width) == len(polyline):
            widths.append(raw_width[::stride])
        else:
            widths.append(np.full((len(selected), 2), np.nan, dtype=float))
    if not points:
        return {}
    return {
        "xy": np.concatenate(points, axis=0),
        "width": np.concatenate(widths, axis=0),
    }


def _nearest_point_stats(
    query_xy: np.ndarray, point_xy: np.ndarray, chunk: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    query_xy = np.asarray(query_xy, dtype=float)[:, :2]
    point_xy = np.asarray(point_xy, dtype=float)[:, :2]
    if len(query_xy) == 0 or len(point_xy) == 0:
        return np.full((len(query_xy),), np.nan, dtype=float), np.full((len(query_xy),), -1, dtype=int)
    distances = np.empty((len(query_xy),), dtype=float)
    indices = np.empty((len(query_xy),), dtype=int)
    for start in range(0, len(query_xy), int(chunk)):
        part = query_xy[start : start + int(chunk)]
        diff = part[:, None, :] - point_xy[None, :, :]
        squared = np.sum(diff * diff, axis=2)
        local_idx = np.argmin(squared, axis=1)
        distances[start : start + len(part)] = np.sqrt(squared[np.arange(len(part)), local_idx])
        indices[start : start + len(part)] = local_idx
    return distances, indices


def off_lane_rate(generated_xy, scenario):
    lane_points = _map_points_from_features(scenario, ["LANE_SURFACE", "LANE_FREEWAY"])
    if lane_points:
        lane_dist, lane_idx = _nearest_point_stats(generated_xy, lane_points["xy"])
        nearest_width = lane_points["width"][lane_idx]
        valid_width = np.isfinite(nearest_width)
        half_width = np.full((len(nearest_width),), 2.0, dtype=float)
        if len(nearest_width):
            half_width[valid_width.any(axis=1)] = np.nanmax(nearest_width[valid_width.any(axis=1)], axis=1)
        half_width = np.where(np.isfinite(half_width) & (half_width > 0), half_width, 2.0)
        return float(np.mean(lane_dist > (half_width + 0.75)))
    return float("nan")


def replay(env, generator, index):
    env.reset(force_seed=index)
    clear_env_crash_flags(env)
    generator.before_episode(env)
    done = False
    while not done:
        generator.log_AV_history()
        _, _, done, _ = step_env(env, [1.0, 0.0])
    generator.update_context()


def measure(env, generator, data, index):
    env.reset(force_seed=index)
    clear_env_crash_flags(env)
    generator.before_episode(env)
    trajectory = np.asarray(generator.generate(), dtype=float)
    adv_name = generator.adv_agent
    clear_env_crash_flags(env)
    env.engine.traffic_manager.set_adv_info(adv_name, trajectory)
    distances, ttc = [], []
    done = crash = False
    step = 0
    while not done:
        _, _, done, _ = step_env(env, [1.0, 0.0])
        step += 1
        ego, adv = env.vehicle, get_adv_object(env, adv_name)
        p, q = object_position(ego), object_position(adv)
        if p is not None and q is not None:
            distances.append(float(np.linalg.norm(q - p)))
            v, w = object_velocity(ego), object_velocity(adv)
            if v is not None and w is not None:
                ttc.append(compute_ttc(p, v, q, w))
        if ego_crashed(env):
            crash = True
            break

    future = trajectory[11:91, :2]
    with (data / f"{index}.pkl").open("rb") as stream:
        scene = pickle.load(stream)
    reference = original_future_xy(scene, str(adv_name))
    ade = np.mean(np.linalg.norm(future - reference, axis=1)) if reference is not None else np.nan
    exposure = np.mean(np.asarray(ttc) < 2.5) if ttc else np.nan
    return np.array(
        [
            100 * crash,
            100 * (crash and step <= 60),
            100 * exposure,
            min(distances, default=np.nan),
            ade,
            100 * off_lane_rate(future, scene),
        ]
    )


def evaluate(data, weights, count):
    generator = AdvGenerator(weights / "generator.bin", seed=0)
    rows = []
    env = make_env(data, count)
    try:
        for index in range(count):
            generator.storage.clear()
            try:
                replay(env, generator, index)
                rows.append(measure(env, generator, data, index))
            except (NavigationError, KeyError, IndexError, AssertionError, ValueError) as exc:
                if count <= 10:
                    raise
                print(f"跳过场景 {index} ({type(exc).__name__} {exc})", flush=True)
                env.close()
                env = make_env(data, count)
    finally:
        env.close()
    if not rows:
        raise RuntimeError("没有有效场景")
    return {"DASH": np.nanmean(rows, axis=0)}, len(rows)
