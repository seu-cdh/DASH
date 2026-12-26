"""Train vanilla TD3 with a constant per-episode attack probability."""

import argparse
from copy import copy
from pathlib import Path
import random

import numpy as np
import torch

from policy import start_episode
from run import WEIGHTS, add_policy_data_arguments, configure_runtime, policy_split, require_generator
from .td3 import ReplayBuffer, TD3


def arguments():
    parser = argparse.ArgumentParser(description="普通 TD3 训练，按验证得分保留一份最优权重")
    add_policy_data_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="新权重文件路径")
    parser.add_argument("--generator", type=Path, default=WEIGHTS / "generator.bin")
    parser.add_argument("--adv-prob", type=float, default=0.0, help="每个训练回合使用对抗场景的概率，默认 0")
    parser.add_argument("--nominal-only", action="store_true", help="只用自然场景训练和验证，无需生成器权重")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--warmup", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.data = args.data.expanduser().resolve()
    args.output = args.output.expanduser().absolute()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"输出文件已存在，请指定新路径 {args.output}")
    if not 0 <= args.adv_prob <= 1:
        parser.error("--adv-prob 必须在 [0, 1] 内")
    if min(args.steps, args.eval_every, args.batch_size) < 1 or args.warmup < 0:
        parser.error("训练和验证参数必须为正数，--warmup 可为零")
    if args.steps <= args.warmup or min(args.steps, 1_000_000) < args.batch_size:
        parser.error("训练步数需超过预热步数，且回放容量须满足批大小")
    if args.nominal_only and args.adv_prob:
        parser.error("--nominal-only 与非零 --adv-prob 不能同时使用")
    if not args.nominal_only:
        require_generator(parser, args.generator)
    return args, *policy_split(parser, args)


def make_env(data, start, count, validation=False):
    from metadrive.envs.real_data_envs.waymo_env import WaymoEnv

    return WaymoEnv(
        dict(
            data_directory=str(data),
            start_scenario_index=start,
            num_scenarios=count,
            sequential_seed=validation,
            crash_vehicle_done=validation,
            horizon=50,
            no_light=True,
            no_static_vehicles=True,
            reactive_traffic=False,
            force_reuse_object_name=True,
            vehicle_config=dict(
                lidar=dict(num_lasers=30, distance=50, num_others=3),
                side_detector=dict(num_lasers=30),
                lane_line_detector=dict(num_lasers=12),
                show_navi_mark=False,
                show_dest_mark=False,
            ),
        )
    )


def validate(agent, generator, args, num_train, num_val):
    # A fresh context prevents validation trajectories entering the training cache.
    if generator is not None:
        generator = copy(generator)
        generator.storage = {}
    env = make_env(args.data, num_train, num_val, validation=True)
    scores = []
    try:
        for adversarial in (False,) if generator is None else (False, True):
            rows = []
            for offset in range(num_val):
                state = start_episode(env, generator, num_train + offset, adversarial)
                done = False
                while not done:
                    if generator is not None and not adversarial:
                        generator.log_AV_history()
                    state, _, done, info = env.step(agent.actor.select_action(state))
                if generator is not None and not adversarial:
                    generator.update_context()
                rows.append(
                    [
                        float(info[key])
                        for key in ("arrive_dest", "route_completion", "crash_vehicle", "out_of_road")
                    ]
                )
            scores.append(np.mean(rows, axis=0))
    finally:
        env.close()

    score = scores[0] @ [0.20, 0.10, -0.10, -0.05]
    if generator is not None:
        score += scores[1] @ [0.40, 0.20, -0.25, -0.10]
    return float(score)


def train(args, num_train, num_val):
    from metadrive.utils.error_class import NavigationError

    generator = None
    if not args.nominal_only:
        from advgen.adv_generator import AdvGenerator

        generator = AdvGenerator(args.generator, args.seed)
    train_generator = generator if args.adv_prob else None
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = make_env(args.data, 0, num_train)
    step = last_eval = 0
    best = -float("inf")
    try:
        env.action_space.seed(args.seed)
        state_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
        bound = float(env.action_space.high[0])
        agent = TD3(state_dim, action_dim, bound)
        replay = ReplayBuffer(state_dim, action_dim, min(args.steps, 1_000_000))
        while step < args.steps:
            adversarial = args.adv_prob > 0 and np.random.random() < args.adv_prob
            for attempt in range(50):
                index = random.randrange(num_train)
                try:
                    state = start_episode(env, train_generator, index, adversarial)
                    break
                except (NavigationError, AssertionError) as exc:
                    if attempt == 49:
                        raise
                    print(f"跳过无法初始化的场景 {index} ({exc})")
                    env.close()
                    env = make_env(args.data, 0, num_train)

            done = False
            while not done and step < args.steps:
                if train_generator is not None:
                    train_generator.log_AV_history()
                if step < args.warmup:
                    action = env.action_space.sample()
                else:
                    noise = np.random.normal(0, bound * 0.1, size=action_dim)
                    action = (agent.actor.select_action(state) + noise).clip(-bound, bound)
                next_state, reward, done, _ = env.step(action)
                replay.add(state, action, next_state, reward, float(done))
                if step >= args.warmup and replay.size >= args.batch_size:
                    agent.train(replay, args.batch_size)
                state = next_state
                step += 1
            if done and train_generator is not None:
                train_generator.update_context()

            if step - last_eval >= args.eval_every or step == args.steps:
                env.close()
                env = None
                last_eval = step
                score = validate(agent, generator, args, num_train, num_val)
                if score > best:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict()}, args.output
                    )
                    best = score
                print(f"TD3  步数 {step}  验证得分 {score:.4f}  最优得分 {best:.4f}", flush=True)
                if step < args.steps:
                    env = make_env(args.data, 0, num_train)
                    env.action_space.seed(args.seed + step)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    config, train_count, val_count = arguments()
    configure_runtime()
    train(config, train_count, val_count)
