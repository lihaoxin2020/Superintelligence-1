"""Online sequence policy gradient on verified math prompts with two cache precisions."""
import argparse
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from checkpoints import build_payload, save_payload
from climb.adapt_data import pack_sft
from climb.checkpoint import load_model, run_dir
from climb.choices import selected_logits
from climb.fetch import digest
from climb.fit import learning_rate
from climb.math_eval import STOPS
from climb.policy_data import FORMAT, archive, batches, grade, question_groups
from climb.runtime import Journal, nparams, revision, write_json
from climb.verify import ensure
from train import build_adamw


def objective(model, group, normalizer, fast=True):
    """Negative advantage times sequence log probability, with a constant global divisor."""
    device = next(model.parameters()).device
    examples, weights = zip(*group, strict=True)
    inputs = [(np.asarray(seq, dtype=np.int64), start) for seq, start in examples]
    (ids, row, col, labels), _ = pack_sft(inputs, device)
    if fast:
        from climb.capped_loss import capped_loss

        raw = selected_logits(model, ids, row, col, raw_logits=True)
        costs, _ = capped_loss(raw, labels, model.cfg.logit_softcap)
    else:
        logits = selected_logits(model, ids, row, col)
        costs = F.cross_entropy(logits.float(), labels, reduction="none")
    advantage = costs.new_tensor(weights)
    return (costs * advantage[row]).sum() / normalizer


@torch.no_grad()
def refresh(sampler, model):
    """Preserve all captured parameter addresses while refreshing the rollout model."""
    for (src, p), (dst, q) in zip(model.named_parameters(), sampler.named_parameters(), strict=True):
        if src != dst or p.shape != q.shape or p.data_ptr() == q.data_ptr():
            raise ValueError("sampling model is incompatible")
        q.copy_(p)


def validate(a):
    ensure(1 <= a.width <= 256 and 2 <= a.draws <= 16 and a.draws * a.width <= 1024, "invalid batch")
    ensure(a.count >= a.width and a.count % a.width == 0, "invalid prompt count")
    ensure(16 <= a.limit <= 448 and a.batch_tokens >= 512 and 0 < a.lr < 0.001, "invalid budget")
    ensure(a.cache in ("bf16", "fp8"), "cache")
    if a.minimum is not None:
        from climb.compact import widths

        widths(a.draws * a.width, a.minimum)
        ensure(a.limit % 16 == 0, "batch compaction requires a multiple of 16")
    ensure(a.source != a.name, "cannot modify parent")


def run(a):
    from climb.kv_kernel import TrialDecoder

    validate(a)
    folder = run_dir(a.name)
    if folder.exists():
        raise FileExistsError(folder)
    tok, tasks, source = question_groups(a.pools, a.count, a.width, a.seed, 512 - a.limit, a.epochs)
    model, parent = load_model(a.source)
    count = nparams(model)
    ensure(count < 100_000_000, "parameter limit")
    sampler = copy.deepcopy(model).requires_grad_(False).bfloat16().eval()
    if a.route_kernel:
        from climb.route_kernel import enable

        enable(model)
    model.train()
    torch.manual_seed(a.seed)
    batch = a.width * a.draws
    decode_opts = dict(temperature=1.0, stops=STOPS, graph=True, fp8=a.cache == "fp8")
    if a.minimum is None:
        decoder = TrialDecoder(sampler, batch, 512, **decode_opts)
    else:
        from climb.compact import CompactDecoder

        decoder = CompactDecoder(sampler, batch, 512, minimum=a.minimum, **decode_opts)
    optimizer = build_adamw(model, a.lr, weight_decay=0.0)
    cfg = dict(
        method="rloo",
        initial=parent,
        version=FORMAT,
        parameters=count,
        steps=len(tasks),
        epochs=a.epochs,
        pools=a.pools,
        seed=a.seed,
        lr=a.lr,
        count=a.count,
        width=a.width,
        draws=a.draws,
        capacity=512,
        limit=a.limit,
        temperature=1.0,
        normalizer=batch * 128,
        loss_kernel=True,
        cache=a.cache,
        batch_tokens=a.batch_tokens,
        route_kernel=a.route_kernel,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        optimizer="fused AdamW",
        precision="BF16 sampler and autocast, FP32 optimizer",
        commit=revision(),
        **({} if a.minimum is None else dict(minimum=a.minimum)),
        **source,
    )
    log = Journal(folder, cfg, "policy", group="online-math", mode=a.wandb)
    dest = folder / "latest.pt"
    evidence = folder / "actions.u16"
    generated = positions = labels = updates = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    try:
        with evidence.open("xb") as fp:
            for step, task in enumerate(tasks, 1):
                before = time.perf_counter()
                lr = learning_rate(step, len(tasks), a.lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                refresh(sampler, model)
                repeated = [t[0] for t in task for _ in range(a.draws)]
                torch.cuda.synchronize()
                sampling = time.perf_counter()
                actions = decoder.generate(repeated, a.limit, include_stop=True)
                torch.cuda.synchronize()
                sampled = time.perf_counter()
                pairs, metrics = grade(task, actions, tok, a.draws, a.limit, minimum=a.minimum)
                ensure(metrics["rollout/slots"] == decoder.last_slots, "generation slot count")
                archive(actions, a.limit).tofile(fp)
                loss = torch.zeros((), device="cuda")
                grad = 0.0
                chunks = 0
                training = time.perf_counter()
                if pairs:
                    for part in batches(pairs, a.batch_tokens):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            term = objective(model, part, cfg["normalizer"])
                        term.backward()
                        loss += term.detach()
                        chunks += 1
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    grad = norm.item()
                    ensure(math.isfinite(loss.item()), "nonfinite loss")
                    optimizer.step()
                    updates += 1
                torch.cuda.synchronize()
                end = time.perf_counter()
                generated += metrics["rollout/generated"]
                positions += metrics["train/positions"]
                labels += metrics["train/response_tokens"]
                metrics.update(
                    {
                        "progress/step": step,
                        "progress/fraction": step / len(tasks),
                        "progress/groups": step * a.width,
                        "progress/generated": generated,
                        "progress/updates": updates,
                        "progress/tokens": positions,
                        "progress/labels": labels,
                        "optim/lr": lr,
                        "optim/grad_norm": grad,
                        "train/loss": loss.item(),
                        "train/chunks": chunks,
                        "speed/step_s": end - before,
                        "speed/rollout_s": sampled - sampling,
                        "speed/learning_s": end - training,
                        "speed/tokens_per_s": metrics["train/positions"] / (end - before),
                        "speed/generated_per_s": metrics["rollout/generated"] / (sampled - sampling),
                        "speed/peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                        "speed/peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "time/loop_s": end - begin,
                    }
                )
                log.log(metrics)
        ensure(updates > 0, "no mixed-reward group")
        save_payload(
            str(dest),
            build_payload(
                model.cfg,
                "rloo",
                len(tasks),
                model,
                complete=True,
                metrics=metrics,
                tokens_seen=positions,
                label_count=labels,
            ),
        )
        write_json(
            folder / "complete.json",
            dict(
                **metrics,
                checkpoint_sha256=digest(dest),
                actions=digest(evidence),
                source=parent,
                commit=cfg["commit"],
            ),
        )
    except BaseException:
        log.close(1)
        raise
    log.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--cache", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--pools", default="gsm,agreed,orca")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--count", type=int, default=8192, help="Distinct questions per pass")
    parser.add_argument("--epochs", type=int, default=1, help="Passes with fresh online draws")
    parser.add_argument("--minimum", type=int, help="Shrink the rollout batch down to this many rows")
    parser.add_argument("--limit", type=int, default=320)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lr", type=float, default=0.000002)
    parser.add_argument("--batch-tokens", type=int, default=12288)
    parser.add_argument("--route-kernel", action="store_true")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    run(parser.parse_args())
