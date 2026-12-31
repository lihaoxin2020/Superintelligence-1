"""Explicitly separate downstream supervision from the fixed pretraining token budget."""
import argparse
import copy
import hashlib
import math
import os
import signal
import time

import torch

from checkpoints import build_payload, save_payload
from climb.adapt_data import get_sources, math_loss, plan, science_loss
from climb.checkpoint import load_model, run_dir
from climb.fetch import digest
from climb.preferences import PairCorpus, preference_loss
from climb.replay import Replay, parent_kl
from climb.runtime import Journal, nparams, revision, write_json
from train import build_adamw


def learning_rate(step, steps, peak):
    warmup = max(1, round(0.04 * steps))
    if step <= warmup:
        return peak * step / warmup
    fraction = (step - warmup) / (steps - warmup)
    return peak * (0.05 + 0.95 * (1 + math.cos(math.pi * fraction)) / 2)


def order_digest(tasks):
    """Identify every source, example, epoch and batch boundary without logging the text."""
    h = hashlib.sha256()
    for epoch, items in tasks:
        h.update(repr((int(epoch), [(source, int(i)) for source, i in items])).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def fit(a):
    if a.epochs < 1 or not 0 < a.lr < 0.01 or a.save_every < 1 or a.positive_weight < 0:
        raise ValueError("invalid training configuration")
    if not math.isfinite(a.retain_kl) or a.retain_kl < 0:
        raise ValueError("retention weight must be finite and nonnegative")
    if a.replay_graph and not a.retain_kl:
        raise ValueError("replay graph requires a positive KL weight")
    if a.loss_kernel and a.method == "science":
        raise ValueError("loss kernel requires a math objective")
    if a.flat_fit and (a.method != "math" or not a.loss_kernel):
        raise ValueError("flat fitting requires --method math --loss-kernel")
    if a.name == a.source:
        raise ValueError("source weights are immutable")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    folder = run_dir(a.name)
    dest = folder / "latest.pt"
    if (folder / "complete.json").exists() or (dest.exists() and not a.resume):
        raise FileExistsError(folder)
    model, initial = load_model(a.source)
    reference = None
    if a.method in ("preference", "rejection"):
        if a.method == "preference" and a.beta <= 0:
            raise ValueError("positive beta required")
        sources = {a.pools: PairCorpus(a.pools, initial["sha256"])}
        reps = {a.pools: 1}
        if a.method == "preference":
            reference = copy.deepcopy(model).eval().requires_grad_(False)
    else:
        sources, reps = get_sources(a.method, a.pools, use_cache=True)
    replay = Replay(a.seed) if a.retain_kl else None
    if replay is not None and reference is None:
        reference = copy.deepcopy(model).eval().requires_grad_(False)
    tasks = plan(sources, reps, a.epochs, a.batch_tokens, a.seed)
    steps = len(tasks)
    if a.profile_steps is not None and (
        a.resume or a.stop_after is not None or not 0 < a.profile_steps < steps
    ):
        raise ValueError("profiles run a nonempty prefix from scratch and do not support stop or resume")
    print(f"{steps} updates over {len(sources)} sources", flush=True)
    if nparams(model) >= 100_000_000:
        raise ValueError("parameter budget exceeded")
    if a.route_kernel:
        from climb.route_kernel import enable

        enable(model)
    model.train()
    packed = None
    if a.flat_fit:
        from climb.flat_fit import FlatFit

        packed = FlatFit(model, a.batch_tokens, max(len(group) for _, group in tasks))
    opt = build_adamw(model, a.lr, weight_decay=0.0)
    start, seen, labels = 0, 0, 0
    if a.resume:
        ckpt = torch.load(dest, map_location="cpu", weights_only=True, mmap=True)
        if ckpt["complete"]:
            raise ValueError("already finished")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        start, seen, labels = ckpt["step"], ckpt["tokens_seen"], ckpt["label_count"]
        torch.set_rng_state(ckpt["rng"])
        torch.cuda.set_rng_state(ckpt["rng_cuda"])
        del ckpt
    kl_backward = None
    if a.replay_graph:
        from climb.kl_graph import ReplayBackward

        kl_backward = ReplayBackward(model, reference, a.retain_kl)
    info = dict(
        method=a.method,
        initial=initial,
        seed=a.seed,
        lr=a.lr,
        epochs=a.epochs,
        batch_tokens=a.batch_tokens,
        steps=steps,
        pools=a.pools,
        parameters=nparams(model),
        repetitions=reps,
        datasets={k: v.meta for k, v in sources.items()},
        positive_weight=a.positive_weight,
        optimizer="fused AdamW",
        gpu=torch.cuda.get_device_name(),
        precision="BF16 autocast, FP32 weights",
        torch=str(torch.__version__),
    )
    if a.record_order:
        info.update(order_sha256=order_digest(tasks))
    if a.save_every != 500:
        info.update(save_every=a.save_every)
    if a.route_kernel:
        info.update(route_kernel=True)
    if a.loss_kernel:
        info.update(loss_kernel=True)
    if a.flat_fit:
        info.update(flat_fit=True)
    if kl_backward is not None:
        info.update(replay_graph=True)
    if a.method == "preference":
        info.update(beta=a.beta, reference=initial["sha256"])
    if replay is not None:
        info.update(retain_kl=a.retain_kl, replay=replay.meta, reference=initial["sha256"])
    if a.profile_steps is not None:
        info.update(profile_steps=a.profile_steps)
        logger = Journal(folder, info, "benchmark", a.wandb, group=a.method + "-profile")
    else:
        logger = Journal(folder, info, "posttrain", a.wandb, group=a.method + "-fit", resume=a.resume)
    write_json(
        folder / f"fit-{start:06d}.json",
        dict(config=info, cli=vars(a), commit=revision(), allocator=os.getenv("PYTORCH_ALLOC_CONF")),
    )
    exiting = False

    def interrupt(signum, frame):
        nonlocal exiting
        exiting = True

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(start + 1, steps + 1):
            begin = time.perf_counter()
            epoch, group = tasks[step - 1]
            examples = [sources[key][i] for key, i in group]
            opt.zero_grad(set_to_none=True)
            lr = learning_rate(step, steps, a.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if packed is not None:
                    loss, stats, n, num_labels = packed(examples)
                elif a.method in ("math", "rejection"):
                    # Use the same ordered groups as preference training. Forward only
                    # successful continuations and count only their positions and labels.
                    selected = [pair[0] for pair in examples] if a.method == "rejection" else examples
                    loss, stats, n, num_labels = math_loss(model, selected, loss_kernel=a.loss_kernel)
                elif a.method == "preference":
                    loss, stats, n, num_labels = preference_loss(
                        model, examples, reference, a.beta, a.positive_weight, loss_kernel=a.loss_kernel
                    )
                else:
                    loss, stats, n, num_labels = science_loss(model, examples, a.positive_weight)
            loss.backward()
            # Release the task graph before the KL backward captures its own nodes.
            loss = loss.detach()
            if replay is not None:
                # Backpropagate separately so the two activation sets do not coexist.
                if kl_backward is not None:
                    kl = kl_backward(replay[step])
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        kl = parent_kl(model, reference, replay[step])
                    (a.retain_kl * kl).backward()
                stats["train/task_loss"] = loss.detach()
                stats["train/replay_kl"] = kl.detach()
                loss = loss.detach() + a.retain_kl * kl.detach()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if not torch.isfinite(loss.detach()).item():
                raise FloatingPointError("nonfinite fit loss")
            opt.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            seen += n
            labels += num_labels
            metrics = {
                "progress/tokens": seen,
                "progress/step": step,
                "progress/fraction": step / steps,
                "progress/epoch": epoch + 1,
                "progress/labels": labels,
                "train/loss": loss.item(),
                "train/batch_examples": len(group),
                "optim/lr": lr,
                "optim/grad_norm": grad.item(),
                "speed/step_s": elapsed,
                "speed/tokens_per_s": n / elapsed,
                "speed/peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "speed/peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                **{k: v.item() for k, v in stats.items()},
            }
            if replay is not None:
                metrics["progress/replay_positions"] = step * replay.meta["positions"]
                metrics["progress/replay_targets"] = step * replay.meta["targets"]
                if kl_backward is not None:
                    metrics["runtime/kl_graph"] = int(kl_backward.replayed)
            if a.profile_steps is not None:
                # Measure the identical batch plan and LR schedule without writing model state.
                logger.log(metrics)
                if step == a.profile_steps or exiting:
                    break
                continue
            stop = exiting or a.stop_after == step
            if stop or step % a.save_every == 0 or step == steps:
                extra = (
                    {}
                    if step == steps
                    else dict(
                        optimizer=opt.state_dict(),
                        rng=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state(),
                    )
                )
                payload = build_payload(
                    model.cfg,
                    a.method,
                    step,
                    model,
                    complete=step == steps,
                    metrics=metrics,
                    tokens_seen=seen,
                    label_count=labels,
                    **extra,
                )
                save_payload(str(dest), payload)
            logger.log(metrics)
            if step == steps:
                write_json(
                    folder / "complete.json",
                    dict(**metrics, checkpoint_sha256=digest(dest), source=initial, commit=revision()),
                )
            if stop:
                break
    except BaseException:
        logger.close(1)
        raise
    logger.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--method", choices=("math", "science", "preference", "rejection"), required=True)
    ap.add_argument(
        "--pools", required=True, help="Ordered names and explicit repetitions, e.g. gsm*2,gsm_aug"
    )
    ap.add_argument(
        "--retain-kl", type=float, default=0.0, help="Penalty for drift from the parent on training text"
    )
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--positive-weight", type=float, default=0.4)
    ap.add_argument("--route-kernel", action="store_true", help="Specialize five-block routing during fit")
    ap.add_argument("--loss-kernel", action="store_true", help="Use row-wise BF16 math cross entropy")
    ap.add_argument(
        "--flat-fit",
        action="store_true",
        help="Compile packed math batches with variable-length attention and combined input projections",
    )
    ap.add_argument("--replay-graph", action="store_true", help="Capture the retained text KL pass only")
    ap.add_argument("--batch-tokens", type=int, default=12288)
    ap.add_argument("--record-order", action="store_true", help="Log a digest of the training example order")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--stop-after", type=int)
    ap.add_argument("--profile-steps", type=int, help="Time a prefix and discard the model and optimizer")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    args = ap.parse_args()
    if args.replay_graph:
        # The task backward and the KL pass share AccumulateGrad nodes. Keep their
        # warmup, capture and replay on one non-default stream.
        with torch.cuda.stream(torch.cuda.Stream()):
            fit(args)
    else:
        fit(args)
