"""Evaluate a vanilla actor in the DASH simulator."""

import torch

from policy import evaluate_suites
from ..networks import Actor, device


def evaluate(data, weights, count, checkpoint, *, nominal_only=False):
    def load_actor(env):
        params = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "base_actor.l1.weight" in params:
            raise ValueError("这是 DASH 的风险条件策略，请使用 python run.py policy")
        actor = Actor(
            env.observation_space.shape[0], env.action_space.shape[0], float(env.action_space.high[0])
        )
        actor.load_state_dict(params.get("actor", params), strict=True)
        return actor.to(device).eval()

    return evaluate_suites(
        data, weights, count, load_actor, risk_gated=False, nominal_only=nominal_only
    )
