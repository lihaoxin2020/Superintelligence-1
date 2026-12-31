"""Check the actual repeated and changed-number training plans, including every prompt boundary."""

import argparse
import hashlib
import struct


from climb.adapt_data import get_sources, plan
from climb.fetch import ROOT, digest
from climb.number_build import AUDIT, NAMES_ALL, ALTERNATES
from climb.practice_build import OUTPUT
from climb.report import journal
from climb.runtime import write_json
from climb.verify import ensure, read

FIXED = "equations*8,agreed*4,rephrased_equations*4,"
CONTROL = "h-tiny-repeat"
EXPERIMENT = "h-tiny-numbers"


def specs(style):
    ensure(style in ("plain", "named"), "unknown trace style")
    name = "tiny_" + style
    alternatives = [pair[int(style == "named")] for pair in ALTERNATES]
    return FIXED + name + "*4", FIXED + ",".join([name, *alternatives])


def fingerprint(pools, repetitions, limit, seed, rows=None):
    """Compare ordered template IDs, within-example labels and exact update boundaries."""
    tasks = plan(pools, repetitions, 1, limit, seed)
    stamp = hashlib.sha256()
    table = {}
    for k, d in pools.items():
        plain = "tiny_" + k.rsplit("_", 1)[-1] if k in NAMES_ALL else k
        key = plain.encode("ascii")
        table[k] = [
            key + b"\0" + struct.pack("<IHH", i, n, x)
            for i, (n, x) in enumerate(zip(d.lengths, d.prompts, strict=True))
        ]
    if rows is not None:
        ensure(len(rows) == len(tasks), "wrong history size")
    count = positions = labels = 0
    for step, (_, group) in enumerate(tasks):
        stamp.update(struct.pack("<I", len(group)))
        for k, i in group:
            stamp.update(table[k][i])
            count += 1
            length = int(pools[k].lengths[i])
            positions += length - 1
            labels += length - int(pools[k].prompts[i])
        if rows is not None:
            r = rows[step]
            ensure(
                (r["train/batch_examples"], r["progress/tokens"], r["progress/labels"])
                == (len(group), positions, labels),
                "wrong training cursor",
            )
    return dict(
        steps=len(tasks), samples=count, positions=positions, labels=labels, batches=stamp.hexdigest()
    )


def schedule(style, spec, seed=1337, limit=12288, rows=None, configuration=None):
    pools, reps = get_sources("math", spec)
    if configuration:
        ensure(
            reps == configuration["repetitions"]
            and {k: v.meta for k, v in pools.items()} == configuration["datasets"],
            "changed examples",
        )
    audit = read(AUDIT)
    base = read(OUTPUT)
    ensure(audit["eligible"], "not enough replacements")
    for name, ds in pools.items():
        if name in NAMES_ALL:
            ensure(
                audit["datasets"][name] == ds.meta and ds.meta["sources"]["previous"] == digest(OUTPUT),
                "uncertified number variants",
            )
        elif name == "tiny_" + style:
            ensure(base["datasets"][name] == ds.meta, "changed original arithmetic pool")
    return fingerprint(pools, reps, limit, seed, rows)


def compare(style, completed=False):
    schedules = []
    records = []
    controls = []
    for key, spec in zip((CONTROL, EXPERIMENT), specs(style), strict=True):
        if not completed:
            schedules.append(schedule(style, spec))
            continue
        path = ROOT / "runs" / key
        proof = read(ROOT / "audit" / "runs" / (key + "-online.json"))
        metadata = read(path / "run.json")
        cfg = metadata["config"]
        ensure(
            proof["metrics"] == digest(path / "metrics.jsonl")
            and proof["metadata"] == digest(path / "run.json")
            and proof["sha256"] == read(path / "complete.json")["checkpoint_sha256"]
            and metadata["id"] == proof["wandb"]["id"]
            and proof["steps"] == proof["wandb"]["matched"],
            "unverified training",
        )
        ensure(
            cfg["pools"] == spec
            and cfg["method"] == "math"
            and cfg["seed"] == 1337
            and cfg["epochs"] == 1
            and cfg["lr"] == 0.0002
            and cfg["batch_tokens"] == 12288,
            "unexpected practice schedule",
        )
        rows = journal(path)
        controls.append(
            (
                {k: v for k, v in cfg.items() if k not in ("pools", "datasets", "repetitions", "order_sha256")},
                [x["optim/lr"] for x in rows],
            )
        )
        schedules.append(schedule(style, spec, rows=rows, configuration=cfg))
        records.append(dict(name=key, weights=proof["sha256"], journal=proof["metrics"]))
    ensure(schedules[0] == schedules[1], "mismatched templates, targets or batch layouts")
    if completed:
        ensure(controls[0] == controls[1], "changed parent or optimization")
    result = dict(style=style, comparison=records, source=digest(AUDIT), **schedules[0])
    print(result)
    if completed:
        write_json(AUDIT.parent / "numbers-matched.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("style", choices=("plain", "named"))
    ap.add_argument("--completed", action="store_true")
    a = ap.parse_args()
    compare(a.style, a.completed)
