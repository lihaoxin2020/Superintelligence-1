"""Compare the BF16 caches of the parameter-matched K and N models at identical positions."""

import argparse
import json
import math
from urllib.parse import urlsplit

import numpy as np
import torch

from climb.cache_bench import GIB, SEED, SOURCE, load_rows, prefill, storage, timed, warmup
from climb.checkpoint import load_model, run_dir
from climb.decode import Decoder
from climb.fetch import ROOT, digest
from climb.head_pairs import CONTROLS, FULL, N_PARAMS
from climb.runtime import Journal, revision, write_json
from climb.verify import config_match, ensure, read
from climb.verify_eval import inspect_metrics

MODES = ("grouped", "full")
LIMITS = ((16, 512), (128, 512), (128, 2048))
ROUNDS = 12
STEPS = 16
WARMUP = 8
ROOT_OUT = ROOT / "audit" / "heads"


def allocation(batch, capacity, heads):
    """Two BF16 tensors per layer, with every cache slot allocated before decoding."""
    return 2 * 2 * 20 * 64 * batch * capacity * heads


def schedule(pair, batch, capacity):
    ensure(pair in (1, 2) and (batch, capacity) in LIMITS, "unexpected cache test")
    offset = pair - 1
    return dict(
        pair=pair,
        grouped=CONTROLS[offset],
        full=FULL[offset],
        seed=SEED,
        dtype="BF16",
        source=SOURCE,
        batch=batch,
        capacity=capacity,
        prefix=capacity - STEPS * ROUNDS - WARMUP,
        rounds=ROUNDS,
        steps=STEPS,
        warmup=WARMUP,
        order=[list(MODES[:: 1 if (i + offset) % 2 == 0 else -1]) for i in range(ROUNDS)],
        selector="full argmax with next input forced",
        cache_bytes=dict(grouped=allocation(batch, capacity, 2), full=allocation(batch, capacity, 8)),
    )


def summarize(cfg, rows):
    """Pool time from both orderings for the same number of tokens."""
    plan = schedule(cfg["pair"], cfg["batch"], cfg["capacity"])
    ensure(all(cfg[k] == v for k, v in plan.items()), "wrong comparison")
    count = cfg["steps"] * cfg["batch"]
    ensure(len(rows) == ROUNDS, "round count")
    for i, (order, row) in enumerate(zip(cfg["order"], rows, strict=True), 1):
        context = cfg["prefix"] + cfg["warmup"] + i * STEPS
        ensure(
            row["round"] == i and row["context"] == context and row["progress/tokens"] == count * i,
            "unmatched timing extent",
        )
        for j, mode in enumerate(order):
            sec = row[mode + "/seconds"]
            ensure(row["order/" + mode] == j and row["cursor/" + mode] == context, "wrong order or cursor")
            ensure(0 < sec < math.inf and math.isclose(row[mode + "/tps"], count / sec), "invalid timing")
    ensure(context == cfg["capacity"], "incomplete decode")
    summary = {}
    for mode in MODES:
        seconds = sum(r[mode + "/seconds"] for r in rows)
        summary["total/" + mode + "_s"] = seconds
        summary["total/" + mode + "_tps"] = count * ROUNDS / seconds
        summary["total/" + mode + "_cache_gib"] = cfg["cache_bytes"][mode] / GIB
    summary["total/grouped_speedup"] = summary["total/full_s"] / summary["total/grouped_s"] - 1
    return summary


def label(cfg):
    return f"heads-{cfg['pair']}-{cfg['batch']}x{cfg['capacity']}"


@torch.inference_mode()
def benchmark(pair, batch, capacity):
    cfg = schedule(pair, batch, capacity)
    folder = run_dir(label(cfg))
    if folder.exists():
        raise FileExistsError(folder)
    tokens, cfg["input_hashes"] = load_rows(batch, capacity)
    ids = torch.tensor(tokens.astype(np.int64), device="cuda")
    cfg.update(commit=revision(), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    torch.cuda.reset_peak_memory_stats()
    forced = ids[:, cfg["prefix"] :].t().contiguous().unsqueeze(-1).unbind(0)
    decoders = {}
    cfg["parents"] = {}
    for key in cfg["order"][0]:
        m, meta = load_model(cfg[key])
        ensure(
            meta["parameters"] == N_PARAMS and m.cfg.n_kv_heads == (2 if key == "grouped" else 8),
            "wrong attention model",
        )
        cfg["parents"][key] = meta
        decoder = Decoder(m.bfloat16(), batch, capacity, stops=())
        ensure(storage(decoder) == cfg["cache_bytes"][key], "wrong allocation")
        decoders[key] = decoder
        prefill(m, ids, cfg["prefix"], {key: decoder})
        logits = warmup(decoder, forced[:WARMUP])
        ensure(
            decoder.cursor.item() == cfg["prefix"] + WARMUP and torch.isfinite(logits).all().item(),
            "graph warmup error",
        )

    log = Journal(folder, cfg, "benchmark", group="decode-heads")
    rows = []
    try:
        for i, order in enumerate(cfg["order"], 1):
            start = WARMUP + (i - 1) * STEPS
            portion = forced[start : start + STEPS]
            row = {
                "round": i,
                "progress/tokens": batch * STEPS * i,
                "context": cfg["prefix"] + start + STEPS,
            }
            for j, key in enumerate(order):
                d = decoders[key]
                sec = timed(d, portion)
                row["order/" + key] = j
                row[key + "/seconds"] = sec
                row[key + "/tps"] = batch * STEPS / sec
                row["cursor/" + key] = d.cursor.item()
            row["experiment/peak_gib"] = torch.cuda.max_memory_allocated() / GIB
            rows.append(row)
            log.log(row)
        result = summarize(cfg, rows)
        log.log(result)
        write_json(folder / "complete.json", dict(config=cfg, summary=result))
    except BaseException:
        log.close(1)
        raise
    log.close()


def verify(pair, batch, capacity):
    import wandb

    path = run_dir(label(schedule(pair, batch, capacity)))
    run = read(path / "run.json")
    end = read(path / "complete.json")
    cfg = run["config"]
    ensure(label(cfg) == path.name and end["config"] == cfg, "metadata mismatch")
    ensure(cfg["input_hashes"] == load_rows(batch, capacity)[1], "training histories changed")
    for mode in MODES:
        folder = run_dir(cfg[mode])
        report = read(ROOT / "audit" / "runs" / (folder.name + "-online.json"))
        parent = cfg["parents"][mode]
        ensure(
            parent["sha256"] == report["sha256"] == digest(folder / "latest.pt")
            and parent["source"] == folder.name
            and parent["parameters"] == N_PARAMS,
            "training checkpoint",
        )
    rows = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
    result = summarize(cfg, rows[:-1])
    inspect_metrics(end["summary"], result)
    inspect_metrics(rows[-1], result)
    parts = urlsplit(run["url"]).path.rstrip("/").split("/")
    ensure(parts[-2:] == ["runs", run["id"]], "server id")
    server = wandb.Api(timeout=45).run("/".join([*parts[-4:-2], run["id"]]))
    ensure(server.state == "finished", "incomplete run")
    config_match(cfg, server.config)
    keys = [k for k in rows[0] if k != "utc"]
    matches = list(server.scan_history(keys=keys))
    ensure(len(matches) == ROUNDS, "missing timings")
    for observed, row in zip(matches, rows[:-1], strict=True):
        inspect_metrics(observed, {k: row[k] for k in keys})
    inspect_metrics(server.summary, result)
    ROOT_OUT.mkdir(exist_ok=True, parents=True)
    record = dict(
        name=path.name,
        run=run["id"],
        config=cfg,
        summary=result,
        matched=len(matches),
        journal=digest(path / "metrics.jsonl"),
        final=digest(path / "complete.json"),
    )
    write_json(ROOT_OUT / (path.name + ".json"), record)
    print(path.name, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", type=int, choices=(1, 2), required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    (verify if args.verify else benchmark)(args.pair, args.batch, args.capacity)
