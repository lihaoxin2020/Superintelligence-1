"""Single-4090 SI1 pilot. Standalone so main.py never advances to SFT implicitly."""
import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

from climb import rematerialize
from climb.architecture import PAIR_SCHEME, architecture, projection_widths
from climb.continued import initialize
from climb.fetch import ROOT, digest
from climb.optim import OptimizerStep
from climb.row_order import plan as row_plan, positions, shuffled_batch
from climb.runtime import (
    EOS,
    UPSTREAM,
    Journal,
    dev_data,
    dev_ids,
    evaluate,
    experiment_config,
    nparams,
    revision,
    write_json,
)
from train import (
    _lr_multiplier,
    _set_lr,
    build_optimizers,
    load_checkpoint,
    save_checkpoint,
)


def masks(ids, window):
    """Same causal/intra-document predicate as upstream, including single-document batches."""
    b, t = ids.shape
    docs = F.pad((ids[:, :-1] == EOS).cumsum(dim=1), (1, 0))

    def full(batch, head, q, k):
        return (q >= k) & (docs[batch, q] == docs[batch, k])

    def local(batch, head, q, k):
        return (q >= k) & ((q - k) < window) & (docs[batch, q] == docs[batch, k])

    kwargs = dict(B=b, H=None, Q_LEN=t, KV_LEN=t, device=ids.device, _compile=True)
    return create_block_mask(full, **kwargs), create_block_mask(local, **kwargs)


def step_batch(buf, offset, step_tokens, seq, micro, device):
    """One lookahead target, no label across EOS, no padding loss even on the last step."""
    n = min(len(buf) - 1 - offset, step_tokens)
    if n <= 0:
        raise ValueError("empty step")
    width = math.ceil(n / (micro * seq)) * micro * seq
    window = np.zeros(width + 1, dtype=np.int64)
    window[: n + 1] = buf[offset : offset + n + 1]
    valid = int(n - np.count_nonzero(window[:n] == EOS))
    if valid == 0:
        raise ValueError("No supervised positions")
    batch = torch.from_numpy(window).to(device)
    x = batch[:-1].view(-1, micro, seq)
    y = batch[1:].clone()
    y[n:] = -100
    y.masked_fill_(batch[:-1] == EOS, -100)
    return x, y.view_as(x), n, valid


def original_config(current, initial):
    """Preserve the W&B launch configuration, requiring the same effective batch on resume."""

    def comparable(cfg):
        cfg = dict(cfg)
        cfg["batch"] = cfg.pop("micro") * cfg.pop("accumulation")
        return cfg

    if comparable(current) != comparable(initial):
        raise ValueError("Different configuration, effective batch or data on resume")
    return initial


def training_execution(model, *, pack_projections=False, route_kernel=False):
    """Opt into the same training-only paths used by independent checkpoint replays."""
    if route_kernel:
        from climb.route_kernel import enable

        enable(model)
    if pack_projections:
        from climb.projections import enable_packing

        enable_packing(model)
    return model


def train(args):
    seq = 2048
    activation_budget = getattr(args, "activation_budget", None)
    if activation_budget is not None and not args.compile:
        raise ValueError("an activation budget requires a compiled loss")
    if args.micro <= 0 or 64 % args.micro:
        raise ValueError("--micro must divide 64")
    if min(args.lr, args.muon_lr) <= 0 or not 0 < args.cooldown < 1:
        raise ValueError("invalid learning rate or cooldown")
    cfg = experiment_config(
        bigram=args.bigram,
        **projection_widths(bigram=args.bigram, full_kv=getattr(args, "full_kv", False)),
        lr=args.lr,
        min_lr=args.lr / 10.0 if args.lr != 0.0006 else 0.00006,
        muon_lr=args.muon_lr,
        cooldown_fraction=args.cooldown,
        micro_batch_size=args.micro,
        grad_accum_steps=64 // args.micro,
        total_tokens=args.tokens,
        phase1_fraction=1.0 if args.recipe.endswith("-shuffled") else 0.7,
        seed=args.seed,
        warmup_steps=args.warmup,
        attn_res_blocks=args.attn_res_blocks,
    )
    step_tokens = cfg.micro_batch_size * cfg.grad_accum_steps * seq
    steps = math.ceil(cfg.total_tokens / step_tokens)
    if any(s <= 0 or s > steps for s in args.snapshot_step):
        raise ValueError("snapshot steps must fall within the training budget")
    if cfg.warmup_steps >= steps:
        raise ValueError("Use a shorter warmup or a larger token budget")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-enabled CUDA GPU is required.")
    device = torch.device("cuda:0")
    cuda_name = torch.cuda.get_device_name(0)
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    folder = ROOT / "runs" / args.name
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        raise ValueError("Invalid run name")
    folder.mkdir(exist_ok=True, parents=True)
    data = ROOT / "corpus" / f"{args.recipe}-{args.tokens}-{args.data_seed}"
    metadata = json.loads((data / "manifest.json").read_text())
    data_hash = digest(data / "train.u16")
    if (
        data_hash != metadata["sha256"]
        or metadata["recipe"] != args.recipe
        or metadata["eos"] != EOS
        or metadata["total_tokens"] != args.tokens
    ):
        raise ValueError("Invalid corpus or digest mismatch")
    buf = np.memmap(data / "train.u16", dtype="<u2", mode="r")
    assert len(buf) == args.tokens + 1 and buf.max() <= EOS and buf[-2] == EOS
    val = dev_data()
    model = architecture(cfg).to(device)
    initial = initialize(vars(args), vars(cfg), metadata, model)
    training_execution(model, pack_projections=args.pack_projections, route_kernel=args.route_kernel)
    if getattr(args, "recompute_mlp", False):
        rematerialize.checkpoint_feed_forward(model)
    size = nparams(model)
    if size >= 100_000_000 or (cfg.attn_res_blocks == 0 and size != 72_903_699):
        raise ValueError(f"Unexpected model size: {size}")
    optimizers = build_optimizers(model, cfg)
    checkpoint = folder / "latest.pt"
    start, cursor = 0, 0
    if args.resume:
        start, cursor = load_checkpoint(str(checkpoint), model, *optimizers, device)
        if cursor != min(start * step_tokens, len(buf) - 1):
            raise RuntimeError("Resume cursor does not match the step number")
        if start >= steps:
            raise ValueError("This run is already complete")
    elif checkpoint.exists():
        raise FileExistsError(checkpoint)
    info = dict(
        recipe=args.recipe,
        parameters=size,
        tokens=cfg.total_tokens,
        data_hash=data_hash,
        steps=steps,
        seed=cfg.seed,
        data_seed=args.data_seed,
        lr=cfg.lr,
        warmup=cfg.warmup_steps,
        micro=cfg.micro_batch_size,
        accumulation=cfg.grad_accum_steps,
        context=seq,
        attn_res_blocks=cfg.attn_res_blocks,
        gpu=cuda_name,
        holdouts=dev_ids(),
        optimizer="NorMuon PS2-55 + AdamW",
        torch=str(torch.__version__),
        upstream=UPSTREAM,
        compile=args.compile,
        precision="bf16 autocast",
    )
    if initial:
        info.update(initial=initial, layout=metadata["layout"], reset_optimizers=True)
    order = None
    if args.transpose_rows:
        order, info["row_order"] = row_plan(vars(cfg))
    if args.dynamic_muon:
        info.update(dynamic_muon=True)
    if args.pack_projections:
        info.update(pack_projections=True)
    if args.route_kernel:
        info.update(route_kernel=True)
    if args.bigram:
        info.update(
            bigram=True, d_ff=cfg.d_ff, bigram_parameters=nparams(model.pair), bigram_scheme=PAIR_SCHEME
        )
    if cfg.n_kv_heads == cfg.n_heads:
        info.update(n_kv_heads=cfg.n_kv_heads, d_ff=cfg.d_ff)
    if cfg.muon_lr != 0.0006 or cfg.cooldown_fraction != 0.1:
        info.update(muon_lr=cfg.muon_lr, cooldown=cfg.cooldown_fraction)
    if args.resume:
        info = original_config(info, json.loads((folder / "run.json").read_text())["config"])
    tracker = Journal(folder, info, "pretrain", args.wandb, group=args.group, resume=args.resume)
    update = OptimizerStep(optimizers, args.graph_muon, args.dynamic_muon)
    description = dict(
        commit=revision(),
        config=vars(cfg),
        args=vars(args),
        dataset=metadata,
        run_id=tracker.run.id,
        start_step=start,
        start_token=cursor,
    )
    if not args.resume:
        write_json(folder / "training.json", description)
    else:
        write_json(folder / f"restart-{start:06d}.json", description)
    exiting = False

    def request_stop(signum, frame):
        nonlocal exiting
        exiting = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def loss_sum(x, y, block_masks):
        logits = model(x, block_masks=block_masks)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")

    wrapped = rematerialize.with_budget(loss_sum, activation_budget)
    loss_fn = torch.compile(wrapped, dynamic=False) if args.compile else wrapped
    print(f"Training {size:,} params; {steps} updates; starting at step {start}; {cuda_name}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    begin = time.monotonic()
    last_eval = {}
    try:
        for step in range(start + 1, steps + 1):
            before = time.monotonic()
            mult = _lr_multiplier(step, steps, cfg.warmup_steps, cfg.min_lr / cfg.lr, cfg.cooldown_fraction)
            _set_lr(optimizers, mult)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            row_ids = positions(order, step - 1) if order is not None else None
            if row_ids is None:
                x, y, spent, count = step_batch(buf, cursor, step_tokens, seq, cfg.micro_batch_size, device)
            else:
                x, y, spent, count = shuffled_batch(buf, row_ids, seq, cfg.micro_batch_size, device)
            total = torch.zeros((), device=device)
            for xb, yb in zip(x, y):
                bm = masks(xb, cfg.sliding_window) if args.compile else None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if args.compile:
                        loss = loss_fn(xb, yb, bm) / count
                    else:
                        logits = model(xb, eos_token_id=EOS)
                        loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten(), reduction="sum") / count
                        del logits
                loss.backward()
                total += loss.detach()
            gnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip, error_if_nonfinite=True
            )
            if not torch.isfinite(total).item():
                raise FloatingPointError(f"non-finite loss on step {step}")
            update()
            torch.cuda.synchronize()
            elapsed = time.monotonic() - before
            cursor += spent
            metrics = {
                "progress/step": step,
                "progress/tokens": cursor,
                "progress/fraction": cursor / args.tokens,
                "progress/phase": 1 if cursor <= args.tokens * cfg.phase1_fraction else 2,
                "train/loss": total.item(),
                "train/labels": count,
                "optim/lr": optimizers[1].param_groups[0]["lr"],
                "optim/muon_lr": optimizers[0].param_groups[0]["lr"],
                "optim/grad_norm": gnorm.item(),
                "speed/step_s": elapsed,
                "speed/tokens_per_s": spent / elapsed,
                "speed/peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "speed/peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "time/segment_s": time.monotonic() - begin,
                "runtime/micro": cfg.micro_batch_size,
                "runtime/accumulation": cfg.grad_accum_steps,
                "runtime/graph_muon": int(update.replayed),
            }
            if getattr(args, "recompute_mlp", False):
                metrics["runtime/recompute_mlp"] = 1
            if activation_budget is not None:
                metrics["runtime/activation_budget"] = activation_budget
            if step % args.eval_every == 0 or step == steps:
                eval_start = time.monotonic()
                last_eval = evaluate(model, val)
                metrics.update(last_eval)
                metrics["eval/seconds"] = time.monotonic() - eval_start
            stop = exiting or step == args.stop_after
            if step % args.save_every == 0 or step == steps or stop or step in args.snapshot_step:
                ckpt_start = time.monotonic()
                save_checkpoint(
                    str(checkpoint),
                    step,
                    cursor,
                    model,
                    *optimizers,
                    cfg,
                    complete=step == steps,
                    metrics={**metrics, "sha256_data": data_hash},
                )
                if step in args.snapshot_step:
                    # Upstream saves by atomic replacement. Linking the current inode preserves
                    # this frozen step while later checkpoints replace their own latest.pt.
                    frozen = folder.parent / f"snapshot-{args.name}-{step:04d}"
                    frozen.mkdir(exist_ok=False)
                    os.link(checkpoint, frozen / "latest.pt")
                    os.link(folder / "training.json", frozen / "training.json")
                metrics["time/checkpoint_s"] = time.monotonic() - ckpt_start
            tracker.log(metrics)
            if step == steps:
                assert cursor == cfg.total_tokens
                write_json(
                    folder / "complete.json",
                    {
                        **metrics,
                        "commit": description["commit"],
                        "sha256_data": data_hash,
                        "checkpoint_sha256": digest(checkpoint),
                        **({"source": initial} if initial else {}),
                    },
                )
            if stop:
                break
    except BaseException:
        tracker.close(1)
        raise
    tracker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--recipe",
        choices=(
            "baseline",
            "quota",
            "curated",
            "curated-clean",
            "extended",
            "repeat",
            "fresh",
            "baseline-shuffled",
            "quota-shuffled",
            "curated-shuffled",
        ),
        default="baseline",
    )
    parser.add_argument("--start-from", help="Completed extended parent for a matched 500M continuation")
    parser.add_argument("--tokens", type=int, default=500_000_000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--data-seed", type=int, default=1337)
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--attn-res-blocks", type=int, default=0)
    allocation = parser.add_mutually_exclusive_group()
    allocation.add_argument("--bigram", action="store_true")
    allocation.add_argument(
        "--full-kv",
        action="store_true",
        help="Eight KV heads and a 1,152-wide feed-forward layer at fixed parameter count",
    )
    parser.add_argument(
        "--transpose-rows",
        action="store_true",
        help="Distribute neighboring sequences across stable-rate updates",
    )
    parser.add_argument("--pack-projections", action="store_true")
    parser.add_argument("--route-kernel", action="store_true")
    parser.add_argument("--lr", type=float, default=0.0006)
    parser.add_argument("--muon-lr", type=float, default=0.0006)
    parser.add_argument("--cooldown", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument(
        "--snapshot-step", type=int, action="append", default=[], help="Repeat for multiple steps"
    )
    parser.add_argument("--resume", action="store_true")
    capture = parser.add_mutually_exclusive_group()
    capture.add_argument("--graph-muon", action="store_true")
    capture.add_argument("--dynamic-muon", action="store_true")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--group", default="p500")
    rematerialize.add_argument(parser)
    train(parser.parse_args())
