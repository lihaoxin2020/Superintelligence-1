"""Describe changes on fixed development items and apply the continuation rule."""

import argparse
import itertools

import numpy as np

from climb.checkpoint import run_dir
from climb.choices import SCIENCE, HEADLINE, VERSION
from climb.fetch import ROOT, digest
from climb.paired import compare_items
from climb.report import curve, journal
from climb.runtime import DEV, write_json
from climb.verify import read, ensure

BASE = "h01-mix-73m-2500m"
CHILDREN = ["j01-repeat-73m-500m", "j02-fresh-73m-500m"]
STEPS = (4000, 8000, 13000, 17000)
TIMELINE = [*(f"snapshot-{BASE}-{k}" for k in STEPS), BASE]
DEST = ROOT / "audit" / "trajectory.json"


def classify(matrix):
    v = np.asarray(matrix, dtype=np.float64)
    ensure(v.ndim == 2 and v.shape[0] == 5 and v.shape[1] > 0, "need five observations")
    ensure(np.isin(v, [0, 1]).all(), "binary matrix required")
    changes = (v[1:] != v[:-1]).sum(axis=0)
    start = v[0] == 1
    return dict(
        n=v.shape[1],
        always=int(((changes == 0) & start).sum()),
        never=int(((changes == 0) & ~start).sum()),
        gained=int(((changes == 1) & ~start).sum()),
        lost=int(((changes == 1) & start).sum()),
        changed_twice_or_more=int((changes >= 2).sum()),
    )


def transition(reference, candidate, values):
    parts = [values[f"{k}/{HEADLINE[k]}"] for k in SCIENCE]
    mean = values["science"]
    delta = np.mean([(p["wins"] - p["losses"]) / p["n"] for p in parts])
    ensure(abs(delta - mean["delta"]) < 1e-10, "inconsistent headline")
    return dict(
        reference=reference,
        candidate=candidate,
        n=sum(p["n"] for p in parts),
        gain=sum(p["wins"] for p in parts),
        loss=sum(p["losses"] for p in parts),
        **{k: mean[k] for k in ("delta", "low", "high")},
    )


def decide(parent, row):
    delta = row["mean"] - parent["mean"]
    wins = sum(row[k] < parent[k] for k in DEV)
    science = row["science"] - parent["science"]
    return dict(
        name=row["name"],
        text_delta=delta,
        domains=wins,
        science_delta=science,
        eligible=delta <= -0.01 + 1e-12 and wins >= 3 and science >= -0.01 - 1e-12,
    )


def select(parent, branches):
    ensure(parent["name"] == BASE and [x["name"] for x in branches] == CHILDREN, "need both branches")
    scores = [decide(parent, x) for x in branches]
    eligible = [(x["text_delta"], x["name"]) for x in scores if x["eligible"]]
    return dict(arms=scores, winner=min(eligible)[1] if eligible else None)


def verify_run(name):
    d = run_dir(name)
    proof = read(ROOT / "audit" / "runs" / (name + "-online.json"))
    report = curve(d)
    record = read(d / "run.json")
    final = read(d / "complete.json")
    ensure(
        proof["wandb"]["matched"] == report["steps"] == proof["steps"]
        and proof["metadata"] == digest(d / "run.json")
        and proof["metrics"] == digest(d / "metrics.jsonl")
        and proof["sha256"] == final["checkpoint_sha256"]
        and proof["mean_loss"] == report["val"][-1]["mean"]
        and report["complete"]
        and proof["tokens"] == report["tokens"] == report["budget"],
        "incomplete training",
    )
    if name == BASE:
        ensure(
            report["tokens"] == 2500000000 and report["recipe"] == "extended" and not report["parent"],
            "unexpected H01 run",
        )
    else:
        paired = read(ROOT / "audit" / "continuation" / "verified.json")
        source = read(run_dir(BASE) / "complete.json")
        ensure(
            report["parent"] == BASE
            and report["lifetime_tokens"] == 3000000000
            and report["data_hash"] == paired["hashes"][report["recipe"]]
            and report["recipe"] == ("repeat", "fresh")[CHILDREN.index(name)]
            and record["config"]["initial"]["sha256"] == source["checkpoint_sha256"]
            and paired["parent"] == source["sha256_data"]
            and paired["matched_masks"],
            "different ancestor or layout",
        )
    return report, journal(d)


def development(name, reference):
    d = run_dir(name + "-dev")
    card = read(d / "run.json")
    info = read(d / "complete.json")
    audit = read(ROOT / "audit" / "evaluations" / (d.name + "-online.json"))
    checksum = audit["sha256"]
    ensure(
        audit["wandb"]["id"] == card["id"]
        and info["evaluator"] == audit["evaluator"] == VERSION
        and audit["metrics"] == digest(d / "metrics.jsonl")
        and info["suite"] == audit["suite"] == "dev"
        and info["model"]["source"] == audit["model"] == name
        and info["model"]["sha256"] == checksum,
        "changed choice evaluation",
    )
    path = run_dir(name)
    if name in TIMELINE[:-1]:
        ensure(
            info["snapshot"]["parent"] == BASE and digest(path / "latest.pt") == checksum,
            "changed snapshot",
        )
    else:
        ensure(read(path / "complete.json")["checkpoint_sha256"] == checksum, "changed model")
    data = {}
    for k in SCIENCE:
        file = d / (k + ".json")
        ensure(digest(file) == audit["predictions"][k], "changed science answers")
        rows = read(file)
        key = (info["files"][k], info["splits"][k], [(r["id"], r["gold"]) for r in rows])
        ensure(reference.setdefault(k, key) == key, "mismatched questions or gold")
        data[k] = [r[HEADLINE[k]] for r in rows]
    score = {k: float(np.mean(v)) for k, v in data.items()}
    score["science"] = float(np.mean(list(score.values())))
    ensure(abs(score["science"] - info["metrics"]["science/score"]) < 1e-12, "science aggregation")
    return data, dict(name=name, checkpoint=checksum, url=card["url"], step=info["model"]["step"], **score)


def evaluate(continuations):
    if DEST.exists() and read(DEST)["continuations"] and not continuations:
        raise ValueError("use --continuations to keep the complete study")
    models = TIMELINE + (CHILDREN if continuations else [])
    runs = {n: verify_run(n) for n in [BASE, *(CHILDREN if continuations else [])]}
    questions = {}
    labels = {}
    points = []
    for index, name in enumerate(models):
        response, row = development(name, questions)
        labels[name] = response
        k = BASE if name in TIMELINE else name
        run, history = runs[k]
        step = STEPS[index] if index < len(STEPS) else run["steps"]
        ensure(row["step"] == step, "wrong training step")
        n = history[step - 1]["progress/tokens"]
        point = next(p for p in run["val"] if p["tokens"] == n)
        offset = 0 if k == BASE else runs[BASE][0]["loop_seconds"]
        result = dict(
            **row,
            model=k,
            tokens=n + run["prior_tokens"],
            loop_s=point["loop_seconds"] + offset,
            text_run=run["url"],
            mean=point["mean"],
            **{task: point[task] for task in DEV},
        )
        print(name, result["tokens"], result["mean"], row["science"])
        points.append(result)
    summaries = [dict(task=k, **classify([labels[n][k] for n in TIMELINE])) for k in SCIENCE]
    pairs = list(itertools.pairwise(TIMELINE))
    if continuations:
        pairs.extend(itertools.combinations([BASE, *CHILDREN], 2))
    changes = [
        transition(a, b, compare_items(a + "-dev", b + "-dev", SCIENCE, 417, 10000)) for a, b in pairs
    ]
    selection = select(points[4], points[5:]) if continuations else None
    print("patterns", summaries)
    for change in changes:
        print("change", change)
    print("continuations", selection)
    write_json(
        DEST,
        dict(
            points=points,
            patterns=summaries,
            changes=changes,
            selection=selection,
            continuations=continuations,
            seed=417,
            resamples=10000,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--continuations", action="store_true")
    evaluate(ap.parse_args().continuations)
