"""Evaluate the DASH checkpoints on local Waymo scenarios."""

import argparse
import logging
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
DATA = ROOT / "data"
METRICS = {
    "generation": ("Collision %", "Early %", "TTC %", "Min dist. m", "ADE m", "Off-lane %"),
    "policy": ("Success %", "Crash %", "Out %", "RC %"),
}


def scenario_count(parser, folder):
    if not folder.is_dir():
        parser.error(f"缺少场景目录 {folder}。请自行准备场景数据")
    count = sum(1 for _ in folder.glob("*.pkl"))
    if not count:
        parser.error(f"{folder} 中没有场景文件")
    for i in range(count):
        if not (folder / f"{i}.pkl").is_file():
            parser.error(f"{folder} 应只含从 0.pkl 连续编号的场景，缺少 {i}.pkl")
    return count


def add_policy_data_arguments(parser):
    parser.add_argument("--data", type=Path, default=DATA / "generation", help="策略训练场景目录")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="按编号从末尾留作验证的比例，默认 %(default)s")
    parser.add_argument("--val-episodes", type=int, default=75, help="每种条件的验证回合上限，默认 %(default)s")


def policy_split(parser, args):
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio 必须大于 0 且小于 1")
    if args.val_episodes < 1:
        parser.error("--val-episodes 必须为正数")
    total = scenario_count(parser, args.data)
    if total < 2:
        parser.error("至少需要两个场景来划分训练集和验证集")
    reserved = min(total - 1, max(1, round(total * args.val_ratio)))
    # A shorter validation run never changes the training split.
    return total - reserved, min(reserved, args.val_episodes)


def require_generator(parser, checkpoint):
    if not checkpoint.is_file():
        parser.error(f"缺少生成器权重 {checkpoint}。仅用自然场景训练或评测策略可加 --nominal-only")
    from importlib.util import find_spec

    if find_spec("advgen.utils_cython") is None:
        parser.error("请先在项目根目录运行 python setup.py build_ext --inplace")


def arguments():
    parser = argparse.ArgumentParser(description="使用本地场景数据和权重评测 DASH")
    parser.add_argument("task", nargs="?", choices=("all", *METRICS), default="all", help="默认运行两项")
    parser.add_argument("--weights", type=Path, default=WEIGHTS, help="本地权重目录")
    parser.add_argument("--generation-data", type=Path, default=DATA / "generation", help="场景生成输入目录")
    parser.add_argument("--policy-data", type=Path, default=DATA / "policy", help="驾驶策略输入目录")
    parser.add_argument("--limit", type=int, help="每项仅取前 N 个场景检查运行流程")
    parser.add_argument(
        "--vanilla-td3",
        type=Path,
        nargs="?",
        const=True,
        metavar="FILE",
        help="评测普通 TD3，默认读取 weights/vanilla_td3.pt",
    )
    parser.add_argument("--nominal-only", action="store_true", help="仅在自然场景评测策略，无需生成器")
    args = parser.parse_args()
    if args.nominal_only and args.task != "policy":
        parser.error("--nominal-only 仅用于 policy 评测")
    if args.vanilla_td3 is not None:
        if args.task != "policy":
            parser.error("--vanilla-td3 仅用于 policy 评测")
        if args.vanilla_td3 is True:
            args.vanilla_td3 = args.weights / "vanilla_td3.pt"
        args.vanilla_td3 = args.vanilla_td3.expanduser().resolve()
        if not args.vanilla_td3.is_file():
            parser.error(f"找不到普通 TD3 的权重文件 {args.vanilla_td3}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零")
    tasks = list(METRICS) if args.task == "all" else [args.task]
    if not args.nominal_only:
        require_generator(parser, args.weights / "generator.bin")
    if "policy" in tasks and args.vanilla_td3 is None and not (args.weights / "policy.pt").is_file():
        parser.error(f"缺少风险条件策略权重 {args.weights / 'policy.pt'}")
    jobs = []
    for task in tasks:
        folder = getattr(args, task + "_data").expanduser().resolve()
        available = scenario_count(parser, folder)
        jobs.append((task, folder, min(args.limit or available, available)))
    return jobs, args


def run(task, folder, count, args):
    label = "DASH"
    if task == "generation":
        from generation import evaluate

        scores, valid = evaluate(folder, args.weights, count)
    elif args.vanilla_td3 is not None:
        from scene_aware.normal_policy.evaluate import evaluate

        label = "Vanilla TD3"
        scores, valid = evaluate(folder, args.weights, count, args.vanilla_td3, nominal_only=args.nominal_only)
    else:
        from policy import evaluate

        scores, valid = evaluate(folder, args.weights, count, nominal_only=args.nominal_only)

    print(f"{label} / {task}  有效场景 {valid}/{count}")
    print(f"{'Condition':<16}" + "".join(f"{key:>14}" for key in METRICS[task]))
    for name, values in scores.items():
        print(f"{name:<16}" + "".join(f"{value:14.2f}" for value in values))


def configure_runtime():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    logging.disable(logging.INFO)
    import torch
    from panda3d.core import loadPrcFileData

    loadPrcFileData("", "model-cache-dir\nnotify-level-device fatal\nnotify-level-task error")
    print("设备", "CUDA" if torch.cuda.is_available() else "CPU", flush=True)


def main():
    jobs, args = arguments()
    configure_runtime()
    for job in jobs:
        run(*job, args)


if __name__ == "__main__":
    main()
