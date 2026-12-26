"""Build the two local coordinate frames used by the motion prior."""

import math

import numpy as np

from advgen import utils, utils_cython


def process_data(features, args):
    states, valid = features["states"], features["valid"]
    observed = valid[:, :11].any(axis=1)
    types = features["types"][observed].reshape(-1)
    if not valid[:2, 10].all() or not np.all(types[:2] == 1):
        raise ValueError("The annotated pair must contain two observed vehicles")

    # The first two tracks are the ego and its interaction partner.
    mappings = []
    for role in (0, 1):
        tracks = states[observed]
        mask = valid[observed]
        kinds = types.copy()
        if role == 1:
            for values in (tracks, mask, kinds):
                values[[0, 1]] = values[[1, 0]]

        last = tracks[0, 10]
        speed = utils.get_dis_point2point((last[5], last[6]))
        normalizer = utils.Normalizer(last[0], last[1], -last[4] + math.radians(90))
        tracks[:, :, :2] = utils_cython.get_normalized(tracks[:, :, :2], normalizer)
        args.image = np.zeros((224, 224, 60), dtype=np.int8)
        agents, spans = utils_cython.get_agents(tracks, mask, kinds, args)
        roads, road_spans, goals = utils_cython.get_roads(features, normalizer, args)
        combined = np.concatenate([spans, road_spans + len(agents)])
        mappings.append(
            dict(
                matrix=np.concatenate([agents, roads]),
                polyline_spans=[slice(a, b) for a, b in combined],
                map_start_polyline_idx=len(spans),
                speed=speed,
                normalizer=normalizer,
                goals_2D=goals,
                image=args.image,
                pair_future_xy=tracks[1, 11:, :2] * mask[1, 11:, None],
                pair_future_valid=mask[1, 11:],
                attack_role_id=role,
            )
        )
    return mappings
