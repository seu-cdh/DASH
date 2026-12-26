"""Closed-loop context and learned adversarial trajectory generation."""

from argparse import Namespace
import random

import numpy as np
import torch


import advgen.utils_cython
from advgen.modeling.vectornet import VectorNet
from advgen.adv_utils import process_data

MDAgentTypeConvert = dict(
    VEHICLE=1,
    PEDESTRIAN=2,
    CYCLIST=3,
    OTHERS=4,
)

MDMapTypeConvert = dict(
    LANE_FREEWAY=1,
    LANE_SURFACE_STREET=2,
    LANE_BIKE_LANE=3,
    ROAD_LINE_BROKEN_SINGLE_WHITE=6,
    ROAD_LINE_SOLID_SINGLE_WHITE=7,
    ROAD_LINE_SOLID_DOUBLE_WHITE=8,
    ROAD_LINE_BROKEN_SINGLE_YELLOW=9,
    ROAD_LINE_BROKEN_DOUBLE_YELLOW=10,
    ROAD_LINE_SOLID_SINGLE_YELLOW=11,
    ROAD_LINE_SOLID_DOUBLE_YELLOW=12,
    ROAD_LINE_PASSING_DOUBLE_YELLOW=13,
    ROAD_EDGE_BOUNDARY=15,
    ROAD_EDGE_MEDIAN=16,
    STOP_SIGN=17,
    CROSSWALK=18,
    SPEED_BUMP=19,
)


def moving_average(data, window_size):
    interval = np.pad(data, window_size // 2, "edge")
    window = np.ones(int(window_size)) / float(window_size)
    res = np.convolve(interval, window, "valid")
    return res


def get_polyline_yaw(polyline):
    polyline_post = np.roll(polyline, shift=-1, axis=0)
    diff = polyline_post - polyline
    polyline_yaw = np.arctan2(diff[:, 1], diff[:, 0])
    polyline_yaw[-1] = polyline_yaw[-2]
    for i in range(len(polyline_yaw) - 1):
        if polyline_yaw[i + 1] - polyline_yaw[i] > 1.5 * np.pi:
            polyline_yaw[i + 1] -= 2 * np.pi
        elif polyline_yaw[i] - polyline_yaw[i + 1] > 1.5 * np.pi:
            polyline_yaw[i + 1] += 2 * np.pi
    return moving_average(polyline_yaw, window_size=5)


def get_polyline_vel(polyline):
    polyline_post = np.roll(polyline, shift=-1, axis=0)
    polyline_post[-1] = polyline[-1]
    diff = polyline_post - polyline
    polyline_vel = diff / 0.1
    return polyline_vel


def resolve_primary_pair_ids(scenario_data, tracks):
    ego = scenario_data["metadata"]["sdc_id"]
    other = next((v for v in scenario_data["metadata"]["objects_of_interest"] if v != ego), None)
    if ego not in tracks or other not in tracks:
        raise KeyError("Missing member of the annotated interaction pair")
    return ego, other, [ego, other] + [k for k in tracks if k != ego and k != other]


def model_config():
    return Namespace(
        hidden_size=128,
        sub_graph_depth=3,
        future_frame_num=80,
        mode_num=32,
        nms_threshold=7.2,
        r3_max_residual_m=3.0,
        r3_ctrl_stride=5,
        r3_refine_prefix_frames=4,
        r3_delta_smooth_passes=1,
    )


class AdvGenerator:
    def __init__(self, weights, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.args = model_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VectorNet(self.args).to(self.device).eval()
        self.model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True))
        self.storage = {}

    def before_episode(self, env):
        self.env = env
        self.ego_traj = []
        key = int(env.current_seed)
        if key not in self.storage:
            self.storage[key] = list(self.parse(env.engine.data_manager._scenario[key]))
        self.scene = self.storage[key]
        self.adv_agent = self.scene[1]

    def log_AV_history(self):
        obj = self.env.engine.get_object("default_agent").get("default_agent")
        self.ego_traj.append(obj.position)

    def update_context(self):
        future = np.asarray(self.ego_traj)[11:91]
        if len(future) >= 10:
            self.scene[2] = future

    @staticmethod
    def parse(scenario_data):
        tracks = scenario_data["tracks"]
        ego, other, ids = resolve_primary_pair_ids(scenario_data, tracks)
        features = AdvGenerator._map_features(scenario_data["map_features"])
        ids = ids[:128]
        states = np.empty((len(ids), 91, 7), dtype=np.float32)
        valid = np.empty((len(ids), 91), dtype=bool)
        types = np.empty(len(ids), dtype=np.int32)
        for i, key in enumerate(ids):
            state = tracks[key]["state"]
            types[i] = MDAgentTypeConvert[tracks[key]["type"]]
            states[i, :, :2] = state["position"][:91, :2]
            for column, field in enumerate(("length", "width", "heading"), start=2):
                states[i, :, column] = np.asarray(state[field][:91]).reshape(-1)
            states[i, :, 5:] = state["velocity"][:91, :2]
            valid[i] = np.asarray(state["valid"][:91]).reshape(-1) > 0
        features.update(states=states, valid=valid, types=types)
        return (
            features,
            other,
            tracks[ego]["state"]["position"][11:, :2],
            tracks[other]["state"]["position"][:11, :2],
        )

    @staticmethod
    def _map_features(map_features):
        capacity = 20_000
        xyz = np.empty((capacity, 3), dtype=np.float32)
        ids = np.empty(capacity, dtype=np.int32)
        kinds = np.empty(capacity, dtype=np.int32)
        start = 0
        for key, feature in map_features.items():
            kind = MDMapTypeConvert[feature["type"]]
            field = "position" if kind == 17 else "polygon" if kind in (18, 19) else "polyline"
            points = np.asarray(feature[field])
            # The trained encoder represents a stop sign with three coincident samples.
            if points.ndim == 1:
                points = np.broadcast_to(points, (len(points), 3))
            end = min(capacity, start + len(points))
            xyz[start:end] = points[: end - start]
            ids[start:end] = int(key)
            kinds[start:end] = kind
            start = end
            if start == capacity:
                break
        return {
            "roadgraph_samples/xyz": xyz[:start],
            "roadgraph_samples/id": ids[:start],
            "roadgraph_samples/type": kinds[:start],
        }

    def generate(self):
        features, _, ego_future, adv_past = self.scene
        batch_mappings = process_data(features, self.args)
        if len(batch_mappings) < 2:
            raise ValueError("Incomplete interaction pair")
        opp_mapping = batch_mappings[1]
        opp_normalizer = opp_mapping.get("normalizer")
        ego_future_xy = np.asarray(ego_future, dtype=np.float32)
        if ego_future_xy.ndim != 2 or ego_future_xy.shape[1] < 2 or opp_normalizer is None:
            raise ValueError("Invalid ego context")

        ego_future_xy_norm = advgen.utils_cython.get_normalized(
            ego_future_xy[:, :2][np.newaxis, :, :].astype(np.float32), opp_normalizer
        )[0]
        pair_future_xy = np.zeros_like(opp_mapping["pair_future_xy"], dtype=np.float32)
        pair_future_valid = np.zeros_like(opp_mapping["pair_future_valid"], dtype=np.float32)
        valid_len = min(len(ego_future_xy_norm), pair_future_xy.shape[0])
        pair_future_xy[:valid_len] = ego_future_xy_norm[:valid_len]
        pair_future_valid[:valid_len] = 1.0
        opp_mapping["pair_future_xy"] = pair_future_xy
        opp_mapping["pair_future_valid"] = pair_future_valid

        with torch.no_grad():
            trajectories = self.model(batch_mappings, self.device)
        if not batch_mappings[1].get("ranked"):
            raise ValueError("Opponent could not be ranked")
        adv_future = np.asarray(trajectories[1, 0], dtype=np.float32)
        adv_pos = np.concatenate((adv_past, adv_future), axis=0)
        adv_yaw = get_polyline_yaw(adv_pos).reshape(-1, 1)
        adv_vel = get_polyline_vel(adv_pos)
        return np.concatenate((adv_pos, adv_vel, adv_yaw), axis=1)
