"""Separate option ranking from the additional likelihood of the correct answer."""

import argparse
import json
import math

import numpy as np

from climb.choices import SCIENCE, HEADLINE
from climb.fetch import ROOT, digest
from climb.joint import development, parent_key
from climb.ledger import entry
from climb.paired import interval
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

H = "h01-mix-73m-2500m"
CELLS = {
    "released": ("r02-science", "r-rank-only", "r-rank-twice", "r-rank-only-twice"),
    H: ("h01-science-retain", "h-rank-only", "h-rank-twice", "h-rank-only-twice"),
}
# A shared set of predictions from all four fits enters each bootstrap draw.
COMPARISONS = {
    "omit likelihood (one pass)": (0, 1),
    "omit likelihood (two passes)": (2, 3),
    "second pass (with likelihood)": (0, 2),
    "second pass (ranking only)": (1, 3),
}
SEED = 44019
REPS = 10000
SCHEDULE = (
    "progress/step",
    "progress/epoch",
    "progress/tokens",
    "progress/labels",
    "train/batch_examples",
    "progress/replay_positions",
    "progress/replay_targets",
    "optim/lr",
)


def check_schedule(history, weight):
    for row in history:
        expected = row["train/rank_loss"] + weight * row["train/answer_nll"]
        ensure(math.isclose(expected, row["train/task_loss"], rel_tol=1e-6), "task loss disagrees")
    return [tuple(r[k] for k in SCHEDULE) for r in history]


def matrix(task, predictions):
    key = HEADLINE[task]
    n = len(predictions[0])
    ensure(
        len(predictions) == 4 and n and all(len(r) == n for r in predictions), "four equal groups required"
    )
    for i, items in enumerate(zip(*predictions, strict=True)):
        ensure(all(r["id"] == i and r["gold"] == items[0]["gold"] for r in items), "unmatched items")
        ensure(all(r[key] in (0, 1) for r in items), "bad accuracy indicator")
    return np.array([[r[key] for r in fit] for fit in predictions]).T


def compare(inputs, reps=REPS):
    rng = np.random.default_rng(SEED)
    values = {}
    for task in SCIENCE:
        items = matrix(task, inputs[task])
        patterns, counts = np.unique(items, axis=0, return_counts=True)
        draws = rng.multinomial(len(items), counts / len(items), size=reps)
        values[task] = np.vstack((items.mean(0), draws @ patterns / len(items)))
    values["science"] = sum(values[t] for t in SCIENCE) / len(SCIENCE)
    values["arc"] = (values["arc_easy"] + values["arc_challenge"]) / 2
    differences = []
    for task, scores in values.items():
        for label, (ref, model) in COMPARISONS.items():
            change = scores[:, model] - scores[:, ref]
            differences.append(dict(task=task, change=label, **interval(change[1:], change[0])))
    return {task: array[0].tolist() for task, array in values.items()}, differences


def analyze(parent):
    inputs = {t: [] for t in SCIENCE}
    invariant, work = None, {}
    records = []
    for i, name in enumerate(CELLS[parent]):
        path = ROOT / "runs" / name
        audit = ROOT / "audit"
        proof = entry(path, audit / "runs" / f"{name}-online.json")
        ensure(proof["method"] == "science" and proof["status"] == "matched", "unverified training")
        cfg = read(path / "run.json")["config"]
        history = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
        weight = (0.4, 0.0)[i % 2]
        passes = 1 + i // 2
        ensure(
            cfg["positive_weight"] == weight
            and cfg["epochs"] == passes
            and cfg["retain_kl"] == 2
            and parent_key(cfg["initial"]) == parent
            and cfg["seed"] == 1337
            and cfg["lr"] == (2e-5 if parent == "released" else 5e-5),
            "unexpected science settings",
        )
        fixed = {k: v for k, v in cfg.items() if k not in ("positive_weight", "epochs", "steps")}
        if invariant is None:
            invariant = fixed
        ensure(invariant == fixed, "mismatched science training")
        schedule = check_schedule(history, weight)
        ensure(work.setdefault(passes, schedule) == schedule, "unmatched optimizer steps")
        visits = sum(r["train/batch_examples"] for r in history)
        ensure(visits == 27183 * passes, "incorrect question count")
        sha = proof["checkpoint"]
        dev = development(name, sha, "-dev", "science/score")
        evaluation = read(audit / "evaluations" / f"{name}-dev-online.json")
        for task in SCIENCE:
            scorefile = path.parent / (name + "-dev") / (task + ".json")
            ensure(digest(scorefile) == evaluation["predictions"][task], "different science outputs")
            inputs[task].append(read(scorefile))
        records.append(
            dict(
                name=name,
                sha256=sha,
                parent=parent,
                epochs=passes,
                positive_weight=weight,
                visits=visits,
                steps=len(history),
                inputs=proof["tokens"],
                labels=proof["labels"],
                replay=proof["replay"],
                seconds=proof["active_s"],
                text=text_loss(name, sha),
                science=dev,
            )
        )
    rates, effects = compare(inputs)
    for i, row in enumerate(records):
        ensure(math.isclose(row["science"], rates["science"][i]), "science score changed")
        row.update({task: v[i] for task, v in rates.items()})
        print(json.dumps(row))
    folder = ROOT / "audit" / "ranking"
    folder.mkdir(exist_ok=True, parents=True)
    write_json(
        folder / (parent + ".json"),
        dict(parent=parent, models=records, effects=effects, seed=SEED, reps=REPS),
    )
    for r in effects:
        print(r["task"], r["change"], *[round(100 * r[k], 2) for k in ("delta", "low", "high")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=CELLS)
    analyze(parser.parse_args().parent)
