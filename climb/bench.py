"""Replay real updates from a local saved checkpoint without modifying any training state."""
import argparse
import json
import math
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

from climb import rematerialize
from climb.architecture import architecture
from climb.fetch import ROOT, digest
from climb.optim import OptimizerStep
from climb.pretrain import masks, step_batch, training_execution
from climb.runtime import Journal, experiment_config, revision, write_json
from climb.varlen import packed_masks
from train import _lr_multiplier, _set_lr, build_optimizers, load_checkpoint


def benchmark(a):
    parent = ROOT / "runs" / a.source
    meta = json.loads((parent / "training.json").read_text())
    params = meta["config"].copy()
    data = meta["dataset"]
    batch = params["micro_batch_size"] * params["grad_accum_steps"]
    if a.micro < 1 or batch % a.micro:
        raise ValueError(f"micro must divide {batch}")
    params.update(micro_batch_size=a.micro, grad_accum_steps=batch // a.micro)
    cfg = experiment_config(**params)
    folder = ROOT / "runs" / a.name
    stream = ROOT / "corpus" / f"{data['recipe']}-{data['total_tokens']}-{data['seed']}" / "train.u16"
    if digest(stream) != data["sha256"]:
        raise ValueError("source stream mismatch")
    buf = np.memmap(stream, dtype="<u2", mode="r")
    seq = cfg.max_seq_len
    span = batch * seq
    steps = math.ceil(cfg.total_tokens / span)
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    model = architecture(cfg).to(device).train()
    training_execution(model, pack_projections=a.pack_projections, route_kernel=a.route_kernel)
    if a.recompute_mlp:
        rematerialize.checkpoint_feed_forward(model)
    opts = build_optimizers(model, cfg)
    update = OptimizerStep(opts, a.graph_muon, a.dynamic_muon)
    ckpt = parent / "latest.pt"
    step, cursor = load_checkpoint(str(ckpt), model, *opts, device)
    if cursor + (a.warmup + a.measure) * span > len(buf) - 1:
        raise ValueError("not enough full steps remaining")
    config = dict(
        source=a.source,
        step=step,
        cursor=cursor,
        micro=a.micro,
        accumulation=batch // a.micro,
        tokens_per_update=span,
        checkpoint=digest(ckpt),
        data_hash=data["sha256"],
        warmup=a.warmup,
        measure=a.measure,
        graph_muon=a.graph_muon,
        dynamic_muon=a.dynamic_muon,
        varlen_capacity=a.varlen,
        route_kernel=a.route_kernel,
        pack_projections=a.pack_projections,
        gpu=torch.cuda.get_device_name(),
        commit=revision(),
    )
    if a.recompute_mlp:
        config["recompute_mlp"] = True
    if a.activation_budget is not None:
        config["activation_budget"] = a.activation_budget
    if a.schedule_steps is not None:
        if a.warmup != 0 or not step + a.measure <= a.schedule_steps <= steps or a.measure < 1:
            raise ValueError("schedule replay needs zero discarded updates and a valid endpoint")
        from climb.runtime import dev_ids

        config.update(schedule_steps=a.schedule_steps, original_steps=steps, holdouts=dev_ids())
        steps = a.schedule_steps
    if a.loss_kernel:
        from climb.capped_loss import capped_loss

        config["loss_kernel"] = True
    group = "throughput" if a.schedule_steps is None else "cooldown"
    swapped = None
    if a.window_order:
        from climb.row_order import shuffled_batch
        from climb.window_replay import layout

        if a.schedule_steps != config.get("original_steps") or a.schedule_steps is None or a.varlen:
            raise ValueError("window replay requires the complete original schedule and ordinary masks")
        order, config["window"] = layout(params, step, a.measure, a.window_order)
        if a.window_order == "transpose":
            swapped = order
        group = "row-replay"
    log = Journal(folder, config, "benchmark", a.wandb, group=group)

    def loss_sum(ids, labels, blocks):
        if a.loss_kernel:
            raw = model(ids, block_masks=blocks, raw_logits=True)
            nll, _ = capped_loss(raw.flatten(0, 1), labels.flatten(), cfg.logit_softcap, round_cap=False)
            return nll.sum()
        logits = model(ids, block_masks=blocks)
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")

    compute = torch.compile(rematerialize.with_budget(loss_sum, a.activation_budget), dynamic=False)
    times = []
    losses = []
    torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(a.warmup + a.measure):
            step += 1
            start = time.perf_counter()
            mult = _lr_multiplier(step, steps, cfg.warmup_steps, cfg.min_lr / cfg.lr, cfg.cooldown_fraction)
            _set_lr(opts, mult)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            if swapped is None:
                x, y, n, count = step_batch(buf, cursor, span, seq, a.micro, device)
            else:
                x, y, n, count = shuffled_batch(buf, swapped[i], seq, a.micro, device)
            total = torch.zeros((), device=device)
            blocks_for_step = (
                packed_masks(buf, cursor, n, a.micro, seq, cfg.sliding_window, device, a.varlen)
                if a.varlen is not None
                else (masks(xb, cfg.sliding_window) for xb in x)
            )
            for xb, yb, blocks in zip(x, y, blocks_for_step, strict=True):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = compute(xb, yb, blocks) / count
                loss.backward()
                total += loss.detach()
            gnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip, error_if_nonfinite=True
            )
            if not torch.isfinite(total).item():
                raise FloatingPointError("non-finite")
            update()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            cursor += n
            if i >= a.warmup:
                times.append(elapsed)
            losses.append(total.item())
            row = {
                "progress/tokens": cursor,
                "profile/step": step,
                "profile/warmup": int(i < a.warmup),
                "profile/loss": total.item(),
                "profile/grad_norm": gnorm.item(),
                "profile/step_s": elapsed,
                "profile/peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "profile/reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            if a.schedule_steps is not None:
                # Each update in a learning-rate replay is part of the experiment.
                row.update(
                    {
                        "progress/step": step,
                        "train/loss": total.item(),
                        "train/labels": int(count),
                        "optim/lr": opts[1].param_groups[0]["lr"],
                        "optim/muon_lr": opts[0].param_groups[0]["lr"],
                    }
                )
                if i == a.measure - 1:
                    from climb.horizon import score

                    score(folder, model, row, config)
                log.log(row)
                continue
            if i >= a.warmup:
                row["profile/tokens_per_s"] = span / elapsed
            if i == a.warmup + a.measure - 1:
                row.update(
                    {
                        "result/median_tps": span / statistics.median(times),
                        "result/aggregate_tps": span / statistics.mean(times),
                        "result/p90_s": float(np.percentile(times, 90)),
                        "result/average_loss": statistics.mean(losses),
                    }
                )
                write_json(folder / "complete.json", {**row, **config, "seconds": times, "losses": losses})
            log.log(row)
    except BaseException:
        log.close(1)
        raise
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--micro", type=int, required=True)
    capture = ap.add_mutually_exclusive_group()
    capture.add_argument("--graph-muon", action="store_true")
    capture.add_argument("--dynamic-muon", action="store_true")
    ap.add_argument(
        "--route-kernel", action="store_true", help="Use the experimental fused residual reduction"
    )
    ap.add_argument("--pack-projections", action="store_true", help="Group QKV and FFN input GEMMs")
    ap.add_argument("--loss-kernel", action="store_true", help="Specialize the compiled pretraining CE")
    ap.add_argument("--varlen", type=int, help="Pad the segment count to a multiple of this size")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--measure", type=int, default=30)
    ap.add_argument("--schedule-steps", type=int, help="Replay a schedule and score the final prefix")
    ap.add_argument("--window-order", choices=("same", "transpose"), help="Replay one full sequence square")
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    rematerialize.add_argument(ap)
    benchmark(ap.parse_args())
