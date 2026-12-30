"""Measure reliance on residual routing or adjacent-token lookups after training."""

import argparse
from contextlib import contextmanager
import json
import math

import numpy as np
import torch

from climb.checkpoint import load_model, run_dir
from climb.fetch import ROOT, digest
from climb.runtime import EOS, Journal, dev_data, dev_ids, revision, write_json
from climb.sensitivity import compare, position_costs, values
from model import BlockAttnRes


def gates(model):
    return {k: m for k, m in model.named_modules() if isinstance(m, BlockAttnRes)}


def weights(module, args):
    blocks, partial = args
    sources = blocks if partial is None else blocks + [partial]
    if len(sources) == 1:
        return sources[0].new_ones((1, *sources[0].shape[:2]))
    keys = module.key_norm(torch.stack(sources, dim=0))
    scores = torch.einsum("d,mbtd->mbt", module.query.float(), keys.float())
    return scores.softmax(dim=0)


def distribution(prob):
    """Reduce over token positions without treating the first singleton gate as attention."""
    alpha = prob.float()
    alpha = alpha / alpha.sum(dim=0, keepdim=True)
    h = -(alpha * torch.clamp(alpha, min=1e-20).log()).sum(dim=0)
    mean = alpha.mean(dim=(1, 2))
    return dict(
        mean=mean,
        peak=alpha.amax(dim=0).mean(),
        entropy=h.mean(),
        variation=((alpha - mean[:, None, None]).abs().sum(dim=0) / 2).mean(),
    )


@torch.inference_mode()
def calibration(model, ids):
    """Collect original gates on training inputs only. No validation tuning."""
    stats = {}

    def collect(key):
        def hook(module, args):
            prob = weights(module, args)
            stats[key] = distribution(prob)

        return hook

    modules = gates(model)
    handles = [layer.register_forward_pre_hook(collect(key)) for key, layer in modules.items()]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            model(ids, eos_token_id=EOS)
    finally:
        for h in handles:
            h.remove()
    if not stats or stats.keys() != modules.keys():
        raise ValueError("missing routing observations")
    return {k: {f: v.tolist() for f, v in record.items()} for k, record in stats.items()}


def constant(mixture):
    def route(module, args, out):
        blocks, partial = args
        sources = blocks if partial is None else blocks + [partial]
        if len(sources) != len(mixture):
            raise ValueError("routing weights do not match model")
        if len(sources) == 1:
            return sources[0]
        p = out.new_tensor(mixture, dtype=torch.float32).view(-1, 1, 1)
        alpha = p.expand(-1, *out.shape[:2])
        v = torch.stack(sources, dim=0)
        return torch.einsum("mbt,mbtd->btd", alpha, v.float()).to(v.dtype)

    return route


@contextmanager
def fixed_gates(model, stats):
    handles = []
    try:
        for key, layer in gates(model).items():
            handles.append(layer.register_forward_hook(constant(stats[key]["mean"])))
        if not handles:
            raise ValueError("no residual gates")
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def zero_parameters(params):
    params = list(params)
    if not params:
        raise ValueError("no parameters")
    original = [p.detach().clone() for p in params]
    try:
        with torch.no_grad():
            for p in params:
                p.zero_()
        yield
    finally:
        with torch.no_grad():
            for p, v in zip(params, original, strict=True):
                p.copy_(v)


def sample_training(source, device, seed):
    meta = json.loads((run_dir(source) / "training.json").read_text())["dataset"]
    name = f"{meta['recipe']}-{meta['total_tokens']}-{meta['seed']}"
    path = ROOT / "corpus" / name / "train.u16"
    if digest(path) != meta["sha256"]:
        raise ValueError("training data changed")
    buf = np.memmap(path, dtype="<u2", mode="r")[:-1]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(buf) - 2048 + 1, size=8)
    chunk = np.stack([buf[start : start + 2048] for start in starts]).astype(np.int64)
    return torch.as_tensor(chunk, device=device), dict(
        stream=meta["sha256"], seed=seed, starts=starts.tolist()
    )


def snapshot_parent(name, info):
    """Limit intermediate probes to immutable, previously evaluated pretraining snapshots."""
    folder = run_dir(name)
    if not name.startswith("snapshot-") or (folder / "run.json").exists():
        raise ValueError("requires a saved snapshot")
    meta = json.loads((folder / "training.json").read_text())
    state = torch.load(folder / "latest.pt", weights_only=True, mmap=True, map_location="cpu")
    metrics = state["metrics"]
    if (
        state["complete"]
        or state["stage"] != "pretrain"
        or state["step"] != info["step"]
        or state["tokens_seen"] != metrics["progress/tokens"]
        or meta["dataset"]["sha256"] != metrics["sha256_data"]
        or "val/mean_loss" not in metrics
    ):
        raise ValueError("not an evaluated pretraining snapshot")
    return metrics


@torch.inference_mode()
def run(args):
    if args.snapshot and not args.source.startswith("snapshot-"):
        raise ValueError("use a saved snapshot")
    model, info = load_model(args.source, completed=not args.snapshot)
    data = dev_data()
    if args.snapshot:
        parent = snapshot_parent(args.source, info)
        ref = position_costs(model, data)
    else:
        ref = values(args.source)
    mask = {k: np.zeros_like(v, dtype=bool) for k, v in data.items()}
    stats = {}
    config = dict(source=info, holdouts=dev_ids(), reps=10000, seed=417, commit=revision())
    if args.snapshot:
        config.update(snapshot=True, tokens=parent["progress/tokens"])
    if gates(model):
        inputs, cfg = sample_training(args.source, "cuda", 47319)
        stats = calibration(model, inputs)
        config.update(calibration=cfg)
        modes = {
            "fixed": fixed_gates(model, stats),
            "uniform": zero_parameters(layer.query for layer in gates(model).values()),
        }
    elif getattr(model.cfg, "bigram", False):
        modes = {"no_lookup": zero_parameters([model.pair.proj.weight])}
    else:
        raise ValueError("expected a residual routing or bigram model")
    if args.by_exposure:
        from climb.pair_usage import check_totals, exposure_files, stratify

        if "no_lookup" not in modes:
            raise ValueError("exposure groups apply only to pair removal")
        setup, bins = exposure_files()
        meta = json.loads((run_dir(args.source) / "training.json").read_text())
        launch = json.loads((run_dir(meta["args"]["name"]) / "run.json").read_text())
        if (
            launch["id"] != meta["run_id"]
            or launch["config"]["bigram_scheme"] != setup["scheme"]
            or meta["dataset"]["sha256"] != setup["sha256"]
        ):
            raise ValueError("exposure bins do not belong to this training stream or lookup")
        config.update(
            exposure=dict(
                groups=setup["groups_sha256"],
                stream=setup["sha256"],
                seed=723,
                reps=10000,
                positions=500_000_000,
            )
        )
    config["modes"] = list(modes)
    folder = run_dir(args.source + "-pathways")
    logger = Journal(folder, config, "diagnostic", args.wandb, group="pathways")
    try:
        results = {}
        extra = {}
        for name, context in modes.items():
            with context:
                costs = position_costs(model, data)
                item = compare(ref, costs, data, mask)
                if args.snapshot and any(
                    abs(v["reference"] - parent[f"val/{k}_loss"]) > 1e-4 for k, v in item.items()
                ):
                    raise ValueError("snapshot loss replay mismatch")
                metrics = {f"{name}/{key}_delta": v["delta"] for key, v in item.items()}
                if args.by_exposure and name == "no_lookup":
                    groups = stratify(ref, costs, bins)
                    check_totals(item, groups)
                    extra["by_exposure"] = groups
                    metrics.update(
                        {
                            f"exposure/{key}_{group}": row["delta"]
                            for key, entries in groups.items()
                            for group, row in entries.items()
                        }
                    )
                if not all(math.isfinite(v) for v in metrics.values()):
                    raise ValueError("nonfinite ablation")
                results[name] = item
                logger.log(metrics)
                print(name, item["mean"], flush=True)
        write_json(folder / "complete.json", dict(**config, results=results, statistics=stats, **extra))
    except BaseException:
        logger.close(1)
        raise
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument(
        "--by-exposure", action="store_true", help="Split pair removal by full-stream counts"
    )
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    run(parser.parse_args())
