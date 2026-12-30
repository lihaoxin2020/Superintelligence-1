"""Compare incremental decode on identical forced histories, independent of task evaluation."""

import argparse
import hashlib
import json
import math
import random
import time
from urllib.parse import urlsplit

import numpy as np
import torch

from climb.checkpoint import load_model, run_dir
from climb.decode import Decoder
from climb.fetch import ROOT, digest, raw_path
from climb.kv_kernel import TrialDecoder
from climb.runtime import EOS, Journal, revision, write_json
from climb.verify import ensure, read
from climb.verify_eval import inspect_metrics

MODES = ("torch", "bf16", "fp8")
PAIRS = (("torch", "bf16"), ("torch", "fp8"), ("bf16", "fp8"))
SOURCE = "quota-500000000-1337"
SEED = 13841
GIB = 2**30


def offsets(stream, batch, capacity, seed=SEED):
    """Choose one span per distinct training document, without padding or crossing EOS."""
    ends = np.flatnonzero(stream[:-1] == EOS)
    lengths = np.diff(np.r_[-1, ends]) - 1
    eligible = np.flatnonzero(lengths >= capacity)
    ensure(batch > 0 and capacity > 0 and len(eligible) >= batch, "not enough eligible documents")
    rng = np.random.default_rng(seed)
    docs = rng.permutation(eligible)[:batch]
    return ends[docs] - lengths[docs] + rng.integers(0, lengths[docs] - capacity + 1)


def load_rows(batch, capacity, seed=SEED):
    source = ROOT / "corpus" / SOURCE
    path = source / "train.u16"
    sha = digest(path)
    ensure(sha == read(source / "manifest.json")["sha256"], "stream digest")
    stream = np.memmap(path, mode="r", dtype="<u2")
    starts = offsets(stream, batch, capacity, seed)
    ids = np.stack([stream[i : i + capacity] for i in starts])
    ensure(ids.shape == (batch, capacity) and ids.max() < EOS, "document bounds")
    return ids, dict(stream=sha, subset=hashlib.sha256(memoryview(ids)).hexdigest())


def schedule(rounds, seed=SEED):
    """Each backend is first, second and last equally often."""
    if rounds <= 0 or rounds % 3:
        raise ValueError("use a positive multiple of three rounds")
    rng = random.Random(seed)
    result = []
    for _ in range(rounds // 3):
        methods = list(MODES)
        rng.shuffle(methods)
        result.extend(methods[i:] + methods[:i] for i in range(3))
    return result


def storage(decoder):
    if isinstance(decoder, TrialDecoder):
        return sum(layer.nbytes for layer in decoder.slots)
    return sum(x.nbytes for kv in decoder.slots for x in kv)


def prefill(model, ids, length, decoders):
    """Use one BF16 prefix pass. Each backend receives the same uncompressed K/V tensors."""

    def final_only(head, args):
        return (args[0][:, -1:],)

    hook = model.lm_head.register_forward_pre_hook(final_only)
    try:
        for i in range(0, len(ids), 8):
            _, past = model(ids[i : i + 8, :length], use_cache=True)
            for cache in decoders.values():
                cache.write_prefill(past, length, start=i)
            del past
    finally:
        hook.remove()
    for d in decoders.values():
        d.first.zero_()
        d.cursor.fill_(length)
        d.positions.fill_(length)
        d.previous.copy_(ids[:, length - 1 : length])
        d.done.zero_()


def warmup(decoder, forced):
    with decoder.use_cache():
        for i, token in enumerate(forced):
            decoder.token.copy_(token)
            if i < 2:
                decoder.step()
                continue
            if decoder.graph is None:
                decoder.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(decoder.graph):
                    final = decoder.step()
            decoder.graph.replay()
    torch.cuda.synchronize()
    return final


def timed(decoder, forced):
    # Include one forced-input copy per token. All paths still compute the full argmax.
    torch.cuda.synchronize()
    start = time.perf_counter()
    for token in forced:
        decoder.token.copy_(token)
        decoder.graph.replay()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def distribution(a, b):
    """KL(a || b) and top-one agreement at the same contexts."""
    ensure(a.shape == b.shape and a.ndim == 3 and a.shape[1] == 1, "expected one logit row per sequence")
    p = a[:, 0].float().log_softmax(-1)
    q = b[:, 0].float().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    ensure(torch.isfinite(kl).all().item(), "nonfinite logit comparison")
    return dict(kl=float(kl.mean()), top1=int(p.argmax(-1).eq(q.argmax(-1)).sum()))


def summarize(rows, cfg):
    n = cfg["batch"]
    block = cfg["steps"]
    rounds = cfg["rounds"]
    capacity = cfg["capacity"]
    ensure(
        len(rows) == rounds and cfg["order"] == schedule(rounds, cfg.get("seed", SEED)),
        "round count or order",
    )
    stats = {}
    seconds = {}
    expected_bytes = n * capacity * 20 * 2 * 2 * 64 * 2
    for mode in MODES:
        size = cfg["cache_bytes"][mode]
        ensure(size == (expected_bytes if mode != "fp8" else expected_bytes * 66 // 128), "KV allocation")
        stats[mode + "/cache_mib"] = size / 2**20
        times = np.array([r[mode + "/seconds"] for r in rows])
        ensure(np.isfinite(times).all() and (times > 0).all(), "invalid elapsed time")
        seconds[mode] = times
        stats[mode + "/aggregate_tps"] = float(n * block * rounds / times.sum())
        stats[mode + "/median_ms_per_step"] = float(np.median(times) * 1000 / block)
        for i, r in enumerate(rows, 1):
            ensure(r["round"] == i and r["progress/tokens"] == i * n * block, "round cursor")
            ensure(r["context"] == capacity - (rounds - i) * block, "context cursor")
            ensure(
                math.isclose(r[mode + "/tps"] * r[mode + "/seconds"], n * block), "throughput calculation"
            )
            ensure(r["order/" + mode] == cfg["order"][i - 1].index(mode), "execution order")
    for a, b in PAIRS:
        key = f"{b}_vs_{a}/"
        wins = np.array([r[key + "top1"] for r in rows])
        kls = np.array([r[key + "kl"] for r in rows])
        ensure(np.isfinite(kls).all() and (kls >= -1e-5).all(), "invalid KL")
        ensure((wins >= 0).all() and (wins <= n).all(), "invalid top-one count")
        stats[key + "agreement"] = float(wins.sum() / (n * rounds))
        stats[key + "mean_kl"] = float(kls.mean())
        stats[key + "speedup"] = float(seconds[a].sum() / seconds[b].sum() - 1)
        stats[key + "faster_blocks"] = int(np.count_nonzero(seconds[b] < seconds[a]))
    stats["experiment/all_backends_peak_gib"] = max(r["experiment/peak_gib"] for r in rows)
    return stats


@torch.inference_mode()
def benchmark(args):
    order = schedule(args.rounds, args.seed)
    n, c = args.batch, args.capacity
    prefix = c - args.steps * args.rounds - args.warmup
    ensure(n > 0 and 0 < prefix and args.steps > 0 and args.warmup >= 4 and c <= 2048, "invalid extent")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise ValueError("requires native E4M3 conversion on SM89 or newer")
    folder = run_dir(args.name)
    if (folder / "run.json").exists():
        raise FileExistsError(folder)
    ids, manifests = load_rows(n, c, args.seed)
    ids = torch.tensor(ids.astype(np.int64), device="cuda")
    model, parent = load_model("released")
    model.bfloat16()
    torch.cuda.reset_peak_memory_stats()
    decoders = {
        "torch": Decoder(model, n, c, stops=()),
        "bf16": TrialDecoder(model, n, c, fp8=False, stops=()),
        "fp8": TrialDecoder(model, n, c, fp8=True, stops=()),
    }
    cfg = dict(
        batch=n,
        capacity=c,
        prefix=prefix,
        steps=args.steps,
        warmup=args.warmup,
        rounds=args.rounds,
        order=order,
        selector="argmax with next input forced",
        seed=args.seed,
        commit=revision(),
        source=SOURCE,
        input_hashes=manifests,
        parent=parent,
        dtype="bfloat16",
        kv_format="e4m3fn",
        cache_bytes={key: storage(d) for key, d in decoders.items()},
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        scale="bf16 per token, KV head and array",
    )
    log = Journal(folder, cfg, "benchmark", args.wandb, group="decode-storage")
    rows = []
    try:
        prefill(model, ids, prefix, decoders)
        tokens = ids[:, prefix:].t().contiguous().unsqueeze(-1).unbind(0)
        approx = {key: warmup(d, tokens[: args.warmup]) for key, d in decoders.items()}
        begin = args.warmup
        for i, methods in enumerate(order, 1):
            segment = tokens[begin : begin + args.steps]
            row = {
                "round": i,
                "progress/tokens": n * i * args.steps,
                "context": prefix + begin + len(segment),
            }
            for slot, key in enumerate(methods):
                sec = timed(decoders[key], segment)
                row.update(
                    {"order/" + key: slot, key + "/seconds": sec, key + "/tps": n * args.steps / sec}
                )
            ensure(
                all(d.cursor.item() == row["context"] for d in decoders.values()), "graph position mismatch"
            )
            for a, b in PAIRS:
                metrics = distribution(approx[a], approx[b])
                row.update({f"{b}_vs_{a}/{k}": value for k, value in metrics.items()})
            begin += len(segment)
            row["experiment/peak_gib"] = torch.cuda.max_memory_allocated() / GIB
            rows.append(row)
            log.log(row)
        result = summarize(rows, cfg)
        log.log(result)
        write_json(folder / "complete.json", dict(config=cfg, summary=result))
    except BaseException:
        log.close(1)
        raise
    log.close()


def verify(name, online):
    root = run_dir(name)
    run, end = read(root / "run.json"), read(root / "complete.json")
    cfg = run["config"]
    ensure(cfg == end["config"], "run metadata")
    ensure(cfg["parent"]["sha256"] == digest(raw_path("released") / "model.safetensors"), "model digest")
    ensure(
        cfg["input_hashes"] == load_rows(cfg["batch"], cfg["capacity"], cfg["seed"])[1], "forced histories"
    )
    rows = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
    result = summarize(rows[:-1], cfg)
    inspect_metrics(end["summary"], result)
    inspect_metrics(rows[-1], result)
    matched = 0
    if online:
        import wandb

        parts = urlsplit(run["url"]).path.rstrip("/").split("/")
        ensure(parts[-2:] == ["runs", run["id"]], "W&B ID")
        remote = wandb.Api(timeout=45).run("/".join([*parts[-4:-2], run["id"]]))
        ensure(remote.state == "finished", "W&B state")
        keys = [k for k in rows[0] if k != "utc"]
        history = list(remote.scan_history(keys=keys))
        ensure(len(history) == len(rows) - 1, f"found {len(history)} timing rows")
        for local, server in zip(rows[:-1], history, strict=True):
            inspect_metrics(server, {k: local[k] for k in keys})
        inspect_metrics(remote.summary, result)
        matched = len(history)
    target = ROOT / "audit" / "decode"
    target.mkdir(parents=True, exist_ok=True)
    record = dict(name=name, url=run["url"], config=cfg, summary=result, matched=matched)
    suffix = "-online" if online else ""
    write_json(target / f"{name}{suffix}.json", record)
    print(name, matched, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--capacity", type=int, default=512)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--online", action="store_true", help="Check a finished run against W&B")
    parsed = ap.parse_args()
    if parsed.verify:
        verify(parsed.name, parsed.online)
    else:
        benchmark(parsed)
