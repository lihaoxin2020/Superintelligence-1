"""Flag concentrated H01 batches using input positions only, then score against verified gradients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from climb.fetch import ROOT, digest
from climb.report import journal
from climb.runtime import EOS, write_json
from climb.verify import ensure, read

FIRST, LAST, BATCH = 5001, 19073, 131072
NAME = "h01-mix-73m-2500m"
STREAM = "extended-2500000000-1337"
AUDIT = ROOT / "audit" / "clip-warning"
LOCK = Path(__file__).with_name("clip_predictions.json")


def describe(x):
    # The first and last fragments can continue outside this update.
    ends = np.flatnonzero(x == EOS) + 1
    widths = np.diff(ends, prepend=0, append=len(x))
    counts = np.bincount(x, minlength=EOS + 1)
    counts[EOS] = 0
    labels = len(x) - len(ends)
    ensure(labels > 0, "no supervised positions")
    largest = int(widths.max())
    repeated = int(counts.max())
    return dict(
        labels=labels,
        longest=largest,
        commonest=repeated,
        document=2 * largest >= len(x),
        token=10 * repeated >= labels,
    )


def fingerprint(rows):
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def receipt(rows, stream):
    selected = [r["step"] for r in rows if r["document"] or r["token"]]
    return dict(
        stream=STREAM,
        sha256=stream,
        first=FIRST,
        last=LAST,
        width=BATCH,
        total=len(rows),
        flagged=len(selected),
        predictions=fingerprint(selected),
        measurements=fingerprint(rows),
    )


def predict():
    source = ROOT / "corpus" / STREAM / "train.u16"
    sha = digest(source)
    ensure(sha == read(ROOT / "audit" / STREAM / "summary.json")["sha256"], "data fingerprint")
    ids = np.memmap(source, mode="r", dtype="<u2")
    ensure(len(ids) == 2_500_000_001 and (len(ids) - 1) // BATCH == LAST, "input length")
    return [dict(step=i, **describe(ids[(i - 1) * BATCH : i * BATCH])) for i in range(FIRST, LAST + 1)], sha


def summarize(features, rows):
    ensure(len(features) == len(rows) > 0, "update count")
    for data, row in zip(features, rows, strict=True):
        ensure(
            data["step"] == row["progress/step"] and row["progress/tokens"] == data["step"] * BATCH,
            "step mismatch",
        )
        ensure(row["train/labels"] == data["labels"], "label count")
    norms = np.asarray([r["optim/grad_norm"] for r in rows])
    ensure(np.isfinite(norms).all() and (norms > 0).all(), "invalid gradient")
    clipped = norms > 1
    doc = np.array([r["document"] for r in features], dtype=bool)
    token = np.array([r["token"] for r in features], dtype=bool)
    results = []
    for name, flag in (("either", doc | token), ("document", doc), ("token", token), ("both", doc & token)):
        hits = int((clipped & flag).sum())
        misses = int((clipped & ~flag).sum())
        total = int(flag.sum())
        other = len(rows) - total
        results.append(
            dict(
                condition=name,
                flagged=total,
                hits=hits,
                false_alarms=total - hits,
                unflagged=other,
                misses=misses,
                correct_negatives=other - misses,
                precision=hits / total if total else None,
                recall=hits / (hits + misses) if hits + misses else None,
                unflagged_rate=misses / other if other else None,
            )
        )
    return results


def score(features, frozen):
    base = ROOT / "runs" / NAME
    online = read(ROOT / "audit" / "runs" / f"{NAME}-online.json")
    run = read(base / "run.json")
    rows = journal(base)
    ensure(
        online["metadata"] == digest(base / "run.json")
        and online["metrics"] == digest(base / "metrics.jsonl"),
        "history changed",
    )
    ensure(
        online["wandb"]["id"] == run["id"] and online["wandb"]["matched"] == len(rows) == LAST + 1,
        "incomplete W&B history",
    )
    ensure(
        "optim/grad_norm" in online["wandb"]["keys"] and run["config"]["data_hash"] == frozen["sha256"],
        "missing norms or different data",
    )
    training = read(base / "training.json")
    ensure(
        training["config"]["grad_clip"] == 1 and not run["config"].get("row_order"), "different protocol"
    )
    results = summarize(features, rows[FIRST - 1 : LAST])
    write_json(
        AUDIT / "score.json", dict(lock=frozen, name=NAME, history=online["metrics"], results=results)
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("predict", "score"))
    args = parser.parse_args()
    features, sha = predict()
    frozen = receipt(features, sha)
    if LOCK.is_file():
        ensure(frozen == read(LOCK), "predictions have changed")
    AUDIT.mkdir(exist_ok=True, parents=True)
    if args.mode == "predict":
        write_json(AUDIT / "receipt.json", frozen)
        print(json.dumps(frozen, indent=2))
    else:
        ensure(frozen == read(LOCK), "predictions must be frozen")
        score(features, frozen)
