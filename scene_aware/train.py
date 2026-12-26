"""Train the risk-conditioned TD3 residual, keeping its nominal actor fixed."""

import argparse
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch

from run import WEIGHTS, add_policy_data_arguments, configure_runtime, policy_split, require_generator
from .learning import GatedReplayBuffer, ResidualLearner
from .risk_router import SceneRiskRouter, read_speed_mps


@dataclass
class Curriculum:
    protect: bool = False
    anchor_weight: float = 0.45
    bias: float = 0.0

    def probability(self, step, warmup, ramp):
        if step < warmup:
            return 0.0
        mix = min((step - warmup) / ramp, 1.0) if ramp else 1.0
        return min(0.04 + 0.14 * mix, 0.10 if self.protect else 0.18)

    def training_gate(self, raw, attack):
        if raw <= 0:
            return 0.0
        if attack:
            return min(0.90, 1.20 * max(0.26, raw))
        return min(raw, 0.08 if self.protect else 0.30)

    def adjust(self, normal, attack):
        success, _, out, _, _, active = normal
        threshold = 0.64 + (0.0025 if self.protect else -0.0025)
        self.protect = success < threshold or out > 0.2025 or active > 0.18
        if success < 0.65 or out > 0.20 or active > 0.18:
            self.anchor_weight = min(0.75, self.anchor_weight + 0.05)
            self.bias = max(-0.12, self.bias - 0.05)
        else:
            self.anchor_weight = max(0.45, self.anchor_weight - 0.025)
            if attack[0] < 0.40:
                self.bias = min(0.16, self.bias + 0.025)
            else:
                self.bias -= np.clip(self.bias, -0.025, 0.025)


def shaped_reward(raw, info, progress, speed, attack):
    reward = 0.25 * np.clip(raw, -6, 6) - 0.10
    reward += 32 * np.clip(progress, 0, 0.03) - 18 * np.clip(-progress, 0, 0.03)
    if progress > 0:
        reward += 0.10 * np.clip(speed / 8, 0, 1)
    reward += 12 * info["arrive_dest"] - 8 * info["out_of_road"]
    reward -= (5.5 if attack else 5.0) * info["crash_vehicle"]
    reward -= 5 * (info["crash_object"] or info["crash_building"])
    return float(reward)


def active_fraction(gates):
    active = False
    hold = sustain = count = 0
    for gate in gates:
        sustain = sustain + 1 if gate >= 0.55 else 0
        if gate >= 0.675 or sustain >= 2 or (active and gate >= 0.55):
            active, hold = True, 3
        elif active and gate < 0.40:
            active = hold > 0
            hold = max(0, hold - 1)
        count += int(active)
    return count / len(gates)


def selection_score(normal, attack):
    ns, nc, no, nr, clean, active = normal
    adv, ac, ao, ar, adv_clean, _ = attack

    def harmonic(a, b):
        return 2 * a * b / max(a + b, 1e-6)

    nominal = ns + 0.25 * clean + 0.40 * nr - 0.55 * no - 0.40 * nc
    adversarial = adv + 0.20 * adv_clean + 0.25 * ar - 0.45 * ao - 0.55 * ac
    risk = 0.22 * nc + 0.33 * ac + 0.22 * no + 0.26 * ao + 0.10 * max(no + ao - nc - ac, 0)
    gap = max(ns - adv, 0) + 0.50 * max(nr - ar, 0) + 0.35 * max(ac - nc, 0)
    gap += 0.28 * max(ao - no, 0) + 0.10 * max(no - ao, 0)
    guard = 3.20 * (max(0.65 - ns, 0) + max(no - 0.20, 0))
    guard += 1.20 * max(0.40 - adv, 0) + 0.80 * max(active - 0.18, 0)
    return (
        4.80 * nominal
        + 2.20 * adversarial
        + 0.80 * harmonic(ns, adv)
        + 0.50 * harmonic(nr, ar)
        + 0.35 * np.clip(1 - risk, 0, 1)
        - 1.50 * gap
        - guard
    )


def validate(agent, generator, data, start, count):
    from policy import drive, make_env

    generator = copy(generator)
    generator.storage = {}
    results = []
    for attack in (False, True):
        env = make_env(data, start, count)
        try:
            rows = []
            for index in range(start, start + count):
                gates = []
                success, crash, out, rc = drive(env, agent, generator, index, attack, True, gates=gates) / 100
                clean = success and not (crash or out)
                rows.append([success, crash, out, rc, float(clean), active_fraction(gates)])
            results.append(np.mean(rows, axis=0))
        finally:
            env.close()
    return results


def train(args, train_size, val_size):
    from advgen.adv_generator import AdvGenerator
    from metadrive.utils.error_class import NavigationError
    from policy import make_env, start_episode

    generator = AdvGenerator(args.generator, args.seed)
    rng = random.Random(args.seed)
    env = make_env(args.data, 0, train_size)
    try:
        agent = ResidualLearner(env, args.initial)
        dims = env.observation_space.shape[0], env.action_space.shape[0]
        low, high, anchors = [
            GatedReplayBuffer(*dims, min(args.steps, n)) for n in (400_000, 400_000, 200_000)
        ]
        curriculum = Curriculum()
        step = last_eval = 0
        best = -float("inf")
        while step < args.steps:
            probability = curriculum.probability(step, args.adv_warmup, args.adv_ramp)
            attack = rng.random() < probability
            for attempt in range(50):
                index = rng.randrange(train_size)
                try:
                    state = start_episode(env, generator, index, attack)
                    break
                except (NavigationError, AssertionError) as exc:
                    if attempt == 49:
                        raise
                    print(f"跳过无法初始化的场景 {index} ({exc})")
                    env.close()
                    env = make_env(args.data, 0, train_size)
            router = SceneRiskRouter()
            raw_gate = router.observe(env)
            route = env.vehicle.navigation.reference_trajectory
            previous = route.local_coordinates(env.vehicle.position)[0] / max(route.length, 1e-6)
            candidates, speeds = [], []
            done = False
            while not done and step < args.steps:
                if not attack:
                    generator.log_AV_history()
                gate = curriculum.training_gate(raw_gate, attack)
                noise_scale = 0.035 * agent.max_action * max(0.25, 1 - gate)
                noise = np.random.normal(0, noise_scale, dims[1])
                action = np.clip(
                    agent.select_action(state, gate) + noise, -agent.max_action, agent.max_action
                )
                action = action.astype(np.float32)
                new_state, raw, done, info = env.step(action)
                next_raw = 0.0 if done else router.observe(env)
                next_gate = curriculum.training_gate(next_raw, attack)
                speeds.append(read_speed_mps(env))
                reward = shaped_reward(raw, info, info["route_completion"] - previous, speeds[-1], attack)
                transition = (state, action, new_state, reward, float(done), gate, next_gate)
                (high if gate >= 0.14 else low).add(*transition)
                if raw_gate <= 0.07:
                    candidates.append(transition)
                if len(low) + len(high) >= args.batch_size:
                    agent.update(
                        low, high, anchors, step, args.batch_size, curriculum.anchor_weight, curriculum.bias
                    )
                state, raw_gate, previous = new_state, next_raw, info["route_completion"]
                step += 1
            clean = not any(
                info[k] for k in ("crash_vehicle", "crash_object", "crash_building", "out_of_road")
            )
            if done and clean and info["arrive_dest"]:
                for transition in candidates:
                    anchors.add(*transition)
            if done and clean and not attack and previous >= 0.60:
                if np.mean(speeds) >= 1.12 and np.mean(np.asarray(speeds) < 1.12) <= 0.32:
                    generator.update_context()
            if step - last_eval >= args.eval_every or step == args.steps:
                env.close()
                env = None
                last_eval = step
                results = validate(agent, generator, args.data, train_size, val_size)
                score = selection_score(*results)
                curriculum.adjust(*results)
                if not np.isfinite(score):
                    raise FloatingPointError("验证得分无效")
                if score > best:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(agent.checkpoint(), args.output)
                    best = score
                print(f"DASH  步数 {step}  验证得分 {score:.4f}  最优得分 {best:.4f}", flush=True)
                if step < args.steps:
                    env = make_env(args.data, 0, train_size)
    finally:
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description="风险条件 TD3 训练，保留验证得分最高的权重")
    add_policy_data_arguments(parser)
    parser.add_argument(
        "--initial", type=Path, default=WEIGHTS / "vanilla_td3.pt", help="普通 TD3 或 DASH 权重"
    )
    parser.add_argument("--generator", type=Path, default=WEIGHTS / "generator.bin")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=350_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--adv-warmup", type=int, default=5000)
    parser.add_argument("--adv-ramp", type=int, default=180_000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.data = args.data.expanduser().resolve()
    if not args.initial.is_file():
        parser.error(f"找不到初始权重 {args.initial}")
    if args.output.exists() or args.output.is_symlink():
        parser.error("输出已存在，请指定新路径")
    if not 2 <= args.batch_size < args.steps or args.batch_size > 400_000:
        parser.error("批大小应在 2 至 400000 之间，训练步数须大于批大小")
    if min(args.adv_warmup, args.adv_ramp) < 0 or args.eval_every < 1:
        parser.error("预热与增长步数须非负，验证参数须为正数")
    require_generator(parser, args.generator)
    train_size, val_size = policy_split(parser, args)
    configure_runtime()
    train(args, train_size, val_size)


if __name__ == "__main__":
    main()
