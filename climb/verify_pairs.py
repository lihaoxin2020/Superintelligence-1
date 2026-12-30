"""Replay every local outcome label and its length-matched preference pair."""

import argparse
from collections import Counter, defaultdict
import json
import math
from urllib.parse import urlsplit

from tokenizers import Tokenizer

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest, raw_path
from climb.preferences import audited_pools, label_samples, prompts
from climb.runtime import write_json
from climb.verify import ensure, read

METRICS = (
    "progress/tokens",
    "progress/groups",
    "progress/fraction",
    "rollout/accepted",
    "rollout/acceptance",
    "rollout/correct",
    "rollout/invalid",
    "rollout/flagged",
    "speed/tokens_per_s",
    "speed/peak_allocated_gib",
)


def lines(path):
    with path.open() as src:
        for line in src:
            yield json.loads(line)


def validate_draws(cfg, data, archive, accepted, rows, tok):
    settings = cfg["settings"]
    n = settings["groups"]
    k = settings["draws"]
    size = settings["batch"] // k
    budget = settings["budget"]
    ensure(len(data) == n and len(rows) == math.ceil(n / size), "rollout length")
    selected = iter(accepted)
    totals = Counter()
    sources = defaultdict(Counter)
    used = generated = 0
    for i, ((prefix, answer, src, idx), record) in enumerate(zip(data, archive, strict=True), 1):
        ensure(record["source"] == src and record["index"] == idx, f"source identity at group {i}")
        samples = record["draws"]
        ensure(len(samples) == k and all(len(s) <= budget for s in samples), f"draw count at group {i}")
        ensure(all(isinstance(t, int) and 0 <= t < 32064 for s in samples for t in s), "invalid token")
        pair, stats = label_samples(samples, answer, tok, budget)
        totals.update(stats)
        by = sources[src]
        by.update(stats)
        by.update(
            groups=1,
            draws=k,
            any_correct=int(stats["correct"] > 0),
            all_correct=int(stats["correct"] == k),
            correct_first=int(label_samples(samples[:1], answer, tok, budget)[1]["correct"]),
        )
        generated += sum(map(len, samples))
        if pair is not None:
            pos, neg = pair
            ensure(
                next(selected, None)
                == dict(prompt=prefix, positive=pos, negative=neg, source=src, index=idx),
                f"pair choice at group {i}",
            )
            used += 1
            by.update(
                pairs=1,
                positive_tokens=len(pos),
                negative_tokens=len(neg),
                absolute_length_gap=abs(len(pos) - len(neg)),
            )
        if i % size == 0 or i == n:
            row = rows[(i - 1) // size]
            expected = {
                "progress/tokens": generated,
                "progress/groups": i,
                "progress/fraction": i / n,
                "rollout/accepted": used,
                "rollout/acceptance": used / i,
                "rollout/correct": totals["correct"] / (i * k),
                "rollout/invalid": totals["invalid"] / (i * k),
                "rollout/flagged": totals["contradiction"],
            }
            ensure(
                all(row[key] == value for key, value in expected.items()), f"rollout journal at group {i}"
            )
            ensure(
                all(math.isfinite(row[key]) and row[key] > 0 for key in METRICS[-2:]),
                "invalid timing or memory",
            )
    ensure(next(selected, None) is None and used == cfg["pairs"] and used > 0, "pair count")
    ensure(generated == cfg["generated_tokens"] and dict(totals) == cfg["counts"], "rollout totals")
    ensure(sum(totals[key] for key in ("invalid", "correct", "wrong")) == n * k, "missing sample")
    return {key: dict(values) for key, values in sources.items()}


def online_rows(settings, rows):
    import wandb

    parts = urlsplit(settings["url"]).path.rstrip("/").split("/")
    ensure(parts[-2:] == ["runs", settings["id"]], "run ID")
    remote = wandb.Api(timeout=45).run("/".join([*parts[-4:-2], settings["id"]]))
    ensure(remote.state == "finished", f"server state {remote.state}")
    history = list(remote.scan_history(keys=list(METRICS)))
    ensure(len(history) == len(rows), f"W&B returned {len(history)} of {len(rows)} batches")
    for i, (local, cloud) in enumerate(zip(rows, history, strict=True), 1):
        for key in METRICS:
            if isinstance(local[key], int):
                ensure(local[key] == cloud[key], f"{key} at batch {i}")
            else:
                ensure(math.isclose(local[key], cloud[key], rel_tol=1e-6), f"{key} at batch {i}")
    for key in METRICS[:8]:
        ensure(math.isclose(remote.summary[key], rows[-1][key], rel_tol=1e-6), f"summary mismatch on {key}")
    return len(history)


def verify(name, online):
    folder = run_dir(name)
    run = read(folder / "run.json")
    record = read(folder / "complete.json")
    cfg = record["settings"]
    ensure(all(record[k] == v for k, v in run["config"].items()) and cfg["name"] == name, "configuration")
    sources = audited_pools(cfg["pools"])
    for key, pool in sources.items():
        ensure(record["source_hashes"][key] == pool.meta["digests"]["tokens.u16"], "source digest")
    source = cfg["source"]
    parent = (
        raw_path("released") / "model.safetensors"
        if source == "released"
        else run_dir(source) / "latest.pt"
    )
    ensure(digest(parent) == record["parent"]["sha256"], "model digest")
    archive = folder / "draws.jsonl"
    pairs = folder / "pairs.jsonl"
    ensure(
        digest(archive) == record["draws_sha256"] and digest(pairs) == record["digest"], "rollout digest"
    )
    tok = Tokenizer.from_file(str(raw_path("released") / "tokenizer.json"))
    data = prompts(sources, cfg["groups"], cfg["seed"], tok)
    rows = list(lines(folder / "metrics.jsonl"))
    stats = validate_draws(record, data, lines(archive), lines(pairs), rows, tok)
    matched = online_rows(run, rows) if online else None
    result = dict(
        name=name,
        url=run["url"],
        model=source,
        digest=record["digest"],
        draws_sha256=record["draws_sha256"],
        generated=record["generated_tokens"],
        seconds=record["seconds"],
        pairs=record["pairs"],
        batches=len(rows),
        matched=matched,
        by_source=stats,
    )
    dest = ROOT / "audit" / "rollouts"
    dest.mkdir(parents=True, exist_ok=True)
    suffix = "-online" if online else ""
    write_json(dest / f"{name}{suffix}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    verify(args.name, args.online)
