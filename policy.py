"""Closed-loop driving suites shared by DASH and vanilla TD3."""

import numpy as np

from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
from scene_aware.risk_router import SceneRiskRouter
from scene_aware.risk_conditioned_td3 import RiskConditionedTD3


def make_env(data, start, count):
    return WaymoEnv(
        dict(
            data_directory=str(data),
            start_scenario_index=start,
            num_scenarios=count,
            sequential_seed=True,
            crash_vehicle_done=True,
            force_reuse_object_name=True,
            horizon=80,
            use_lateral_reward=True,
            no_light=True,
            no_static_vehicles=True,
            reactive_traffic=False,
            success_reward=10.0,
            out_of_road_penalty=10.0,
            crash_vehicle_penalty=5.0,
            crash_object_penalty=5.0,
            driving_reward=1.0,
            vehicle_config=dict(
                lidar=dict(num_lasers=30, distance=50, num_others=3),
                side_detector=dict(num_lasers=30),
                lane_line_detector=dict(num_lasers=12),
                show_navi_mark=False,
                show_dest_mark=False,
            ),
        )
    )


def start_episode(env, generator, index, adversarial):
    state = env.reset(force_seed=index)
    if generator is not None:
        generator.before_episode(env)
        if adversarial:
            trajectory = generator.generate()
            env.engine.traffic_manager.set_adv_info(generator.adv_agent, list(trajectory))
    return state


def drive(env, policy, generator, index, adversarial, risk_gated, *, gates=None):
    state = start_episode(env, generator, index, adversarial)
    router = SceneRiskRouter() if risk_gated else None
    done = False
    while not done:
        if generator is not None and not adversarial:
            generator.log_AV_history()
        obs = np.asarray(state, dtype=np.float32)
        if router is None:
            action = policy.select_action(obs)
        else:
            gate = router.observe(env)
            if gates is not None:
                gates.append(gate)
            action = policy.select_action(obs, gate=gate)
        state, _, done, info = env.step(action)

    success = bool(info.get("arrive_dest"))
    crash = any(info.get(k) for k in ("crash_vehicle", "crash_object", "crash_building"))
    off_road = bool(info.get("out_of_road"))
    completion = float(info.get("route_completion", 0.0))
    if generator is not None and not adversarial and completion >= 0.60 and not (crash or off_road):
        generator.update_context()
    return np.array([success, crash, off_road, completion], dtype=float) * 100


def evaluate_suites(data, weights, count, load_policy, *, risk_gated, nominal_only=False):
    generator = None
    suites = [("Nominal", 0)]
    if not nominal_only:
        from advgen.adv_generator import AdvGenerator

        # Nominal trajectories supply policy feedback to the next suites.
        generator = AdvGenerator(weights / "generator.bin", seed=0)
        attacked = count // 10 * 5 + min(count % 10, 5)
        mixed = "Mixed-50" if 2 * attacked == count else f"Mixed {attacked}/{count}"
        suites.extend([("Adversarial", 10), (mixed, 5)])
    policy = None
    scores = {}
    for name, slots in suites:
        env = make_env(data, 0, count)
        try:
            if policy is None:
                policy = load_policy(env)
            rows = [drive(env, policy, generator, i, i % 10 < slots, risk_gated) for i in range(count)]
            scores[name] = np.mean(rows, axis=0)
        finally:
            env.close()
    return scores, count


def evaluate(data, weights, count, *, nominal_only=False):
    def load_policy(env):
        return RiskConditionedTD3(env, weights)

    return evaluate_suites(
        data, weights, count, load_policy, risk_gated=True, nominal_only=nominal_only
    )
