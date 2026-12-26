"""Fine-tune the risk ranker and the trajectory refiner on a frozen DenseTNT prior."""

import argparse
from pathlib import Path
import pickle
import random

import numpy as np
import torch

from run import DATA, WEIGHTS, configure_runtime, scenario_count
from .adv_generator import AdvGenerator, model_config
from .modeling.vectornet import VectorNet
from .adv_utils import process_data
from .objectives import ranking_loss, refinement_loss
from .utils_cython import get_normalized


def read_scene(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def load_examples(folder, count):
    labels = torch.load(folder / "labels.pt", weights_only=True, map_location="cpu")
    records = labels["records"]
    paths = {}
    for i in range(count):
        path = folder / f"{i}.pkl"
        key = str(read_scene(path)["id"])
        if key in paths:
            raise ValueError(f"场景 ID 重复 {key}")
        paths[key] = path
    if paths.keys() != records.keys():
        raise ValueError("场景 ID 与排序标签未一一对应")
    for key, row in records.items():
        indices = row["index"].tolist()
        n = len(indices)
        if not n or indices != sorted(set(indices)) or min(indices) < 0 or max(indices) >= 32:
            raise ValueError(f"场景 {key} 的候选编号应在 0 至 31 之间且严格递增")
        if row["trajectory"].shape != (n, 80, 2) or not torch.isfinite(row["trajectory"]).all():
            raise ValueError(f"场景 {key} 的候选轨迹无效")
        for field in ("score", "collision", "step", "distance"):
            if row[field].shape != (n,) or not torch.isfinite(row[field]).all():
                raise ValueError(f"场景 {key} 的 {field} 标签无效")
    hard = set(labels.get("hard_ids", []))
    if not hard.issubset(paths):
        raise ValueError("轨迹修正名单中存在未知场景")
    return paths, records, sorted(hard)


def scene_loss(model, config, scene, label, stage, device):
    features = AdvGenerator.parse(scene)[0]
    mapping = process_data(features, config)
    item = mapping[1]
    decoder = model.decoder
    with torch.no_grad():
        encoded = model.encode(mapping, device)
    hidden = encoded[2]
    ego = torch.as_tensor(item["pair_future_xy"], device=device)
    valid = torch.as_tensor(item["pair_future_valid"], device=device, dtype=torch.bool)
    if not valid.any():
        raise ValueError(f"场景 {scene['id']} 缺少自车未来轨迹")
    if stage == "rank":
        # Use the very trajectories rolled out for these labels, in candidate order.
        local = get_normalized(label["trajectory"].numpy(), item["normalizer"])
        bank = torch.as_tensor(local, device=device)
        scores = label["score"].to(device)
        metrics = decoder.build_r3_metric_tensor(scores)
        if len(scores) < config.mode_num:
            metrics[:, 1] = 1 - label["index"].to(scores) / (config.mode_num - 1)
        ranked = decoder.r3_head.score_candidates(
            bank,
            metrics,
            hidden[1, 0],
            decoder.encode_pair_future_context(item, device),
            ego,
            valid,
        )
        return ranking_loss(ranked["risk_logits"], label)

    with torch.no_grad():
        bank, prior = decoder.candidates(1, item, *encoded, device)
    top, edited, _, logits = decoder.run_r3_head(1, item, bank, prior, hidden, device)
    sizes = torch.as_tensor(features["states"][:2, 11:, 2:4], device=device)
    return refinement_loss(bank[top], edited, logits, ego, valid, sizes)


def trainable(model, stage):
    params = []
    for name, param in model.named_parameters():
        head = name.startswith(("decoder.r3_head.", "decoder.attack_pair_context_encoder."))
        refiner = name.startswith("decoder.r3_head.refine_")
        enabled = head and refiner == (stage == "refine")
        param.requires_grad_(enabled)
        if enabled:
            params.append(param)
    return params


def train(args, count):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    paths, labels, hard = load_examples(args.data, count)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = model_config()
    model = VectorNet(config)
    state = torch.load(args.prior, weights_only=True, map_location="cpu")
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or any(
        not k.startswith(("decoder.r3_head.", "decoder.attack_pair_context_encoder.")) for k in missing
    ):
        raise ValueError("预训练权重与 DenseTNT 主干不匹配")
    if not args.rank_epochs and any(not k.startswith("decoder.r3_head.refine_") for k in missing):
        raise ValueError("单独修正时需提供带排序器的权重")
    model.to(device).eval()
    for stage, epochs, keys in [
        ("rank", args.rank_epochs, list(paths)),
        ("refine", args.refine_epochs, hard or list(paths)),
    ]:
        if not epochs:
            continue
        params = trainable(model, stage)
        model.decoder.r3_head.train()
        optimizer = torch.optim.Adam(params, lr=args.lr)
        for epoch in range(epochs):
            random.shuffle(keys)
            chosen = keys[: args.limit]
            total = 0.0
            for start in range(0, len(chosen), args.batch_size):
                batch = chosen[start : start + args.batch_size]
                optimizer.zero_grad(set_to_none=True)
                for key in batch:
                    loss = scene_loss(model, config, read_scene(paths[key]), labels[key], stage, device)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"场景 {key} 的损失无效")
                    (loss / len(batch)).backward()
                    total += loss.item()
                torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
                optimizer.step()
            print(
                f"{stage}  轮次 {epoch + 1}/{epochs}  场景 {len(chosen)}  损失 {total / len(chosen):.5f}",
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(model.state_dict(), stream)


def main():
    parser = argparse.ArgumentParser(description="冻结 DenseTNT，依次训练风险排序与轨迹修正模块")
    parser.add_argument("--data", type=Path, default=DATA / "ranking")
    parser.add_argument("--prior", type=Path, default=WEIGHTS / "densetnt.bin")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank-epochs", type=int, default=10)
    parser.add_argument("--refine-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--limit", type=int, help="每个阶段每轮最多使用的场景数")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("输出已存在，请指定新路径")
    if min(args.rank_epochs, args.refine_epochs) < 0 or not (args.rank_epochs or args.refine_epochs):
        parser.error("轮数不能为负，至少训练一个阶段")
    if args.batch_size < 1 or args.lr <= 0 or (args.limit is not None and args.limit < 1):
        parser.error("批大小、学习率和场景上限必须大于零")
    if not args.prior.is_file() or not (args.data / "labels.pt").is_file():
        parser.error("请提供初始权重和场景目录下的 labels.pt")
    count = scenario_count(parser, args.data)
    configure_runtime()
    train(args, count)


if __name__ == "__main__":
    main()
