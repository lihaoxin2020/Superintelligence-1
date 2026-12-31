"""Cross the explanation style of GSM8K originals with that of their rewrites."""

import argparse
import numpy as np

from climb.fetch import ROOT, digest
from climb.instruction import Corpus
from climb.joint import development, parent_key
from climb.ledger import entry
from climb.near_math import RECEIPT, scores
from climb.paired import interval
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

SEED = 82521
REPS = 10000
H = "h01-mix-73m-2500m"
# Order: long/long, short/long, long/short, short/short.
CELLS = {
    "released": ("r06-math-full", "r03-math", "r07-math-rewrites", "r05-math"),
    H: ("h01-math-full", "h01-math-originals", "h01-math-rewrites", "h01-math-compact"),
}
EFFECTS = {
    "originals": (-0.5, 0.5, -0.5, 0.5),
    "rewrites": (-0.5, -0.5, 0.5, 0.5),
    "both": (-1, 0, 0, 1),
    "interaction": (1, -1, -1, 1),
}
SUITES = (("dev", "gsm8k-dev", 512), ("proxy", "openmath-proxy", 1024))


def pool_spec(i):
    x = "equations" if i % 2 else "gsm"
    y = "rephrased_equations" if i >= 2 else "rephrased"
    return f"{x}*2,agreed,{y},gsm_aug,stories,orca"


def prompt_check(before, after):
    ensure(len(before) == len(after) > 0, "training rows")
    reduced = 0
    for i in range(len(before)):
        a, n = before[i]
        b, m = after[i]
        ensure(n == m and np.array_equal(a[:n], b[:m]), "different training prompt")
        ensure(len(b) < len(a) or np.array_equal(a, b), "expected same or shorter solution")
        reduced += int(len(b) < len(a))
    ensure(reduced > 0, "no solutions shortened")
    return reduced


def effects(rows, excluded=(), reps=REPS, *, contrasts=EFFECTS):
    """Collapse repeated four-model outcomes before drawing the paired bootstrap."""
    ensure(len(rows) == 4 and len(rows[0]) > 0, "four cells required")
    n = len(rows[0])
    ensure(
        all(len(group) == n and all(r["id"] == i for i, r in enumerate(group)) for group in rows),
        "unpaired decisions",
    )
    excluded = set(excluded)
    ensure(excluded < set(range(n)), "empty or invalid selection")
    all_items = np.array([[r["correct"] for r in group] for group in rows])
    ensure(np.isin(all_items, [0, 1]).all(), "non-binary outcome")
    keep = [i for i in range(n) if i not in excluded]
    categories, counts = np.unique(all_items[:, keep].T, axis=0, return_counts=True)
    values = categories @ np.array(list(contrasts.values())).T
    point = counts @ values / len(keep)
    rng = np.random.default_rng(SEED)
    samples = rng.multinomial(len(keep), counts / len(keep), size=reps) @ values / len(keep)
    return {key: dict(n=len(keep), **interval(samples[:, i], point[i])) for i, key in enumerate(contrasts)}


def analyze(parent):
    shortened = {
        a: prompt_check(Corpus(a), Corpus(b))
        for a, b in (("gsm", "equations"), ("rephrased", "rephrased_equations"))
    }
    near = read(RECEIPT)
    records = []
    by_task = {k: [] for _, k, _ in SUITES}
    settings = {}
    for i, name in enumerate(CELLS[parent]):
        folder = ROOT / "runs" / name
        meta = entry(folder, ROOT / "audit" / "runs" / f"{name}-online.json")
        ensure(meta["status"] == "matched" and meta["method"] == "math", "missing training verification")
        config = read(folder / "run.json")["config"]
        ensure(parent_key(config["initial"]) == parent and config["pools"] == pool_spec(i), "wrong cell")
        ensure(
            config["steps"] == meta["steps"] and config["epochs"] == 1 and config["seed"] == 1337,
            "schedule",
        )
        same = {k: v for k, v in config.items() if k not in ("steps", "pools", "datasets", "repetitions")}
        if i == 0:
            first = same
        ensure(same == first, "different training settings")
        count = positions = labels = 0
        for key, times in config["repetitions"].items():
            corpus = Corpus(key)
            ensure(corpus.meta == config["datasets"][key], "changed source")
            count += len(corpus) * times
            positions += (len(corpus.raw) - len(corpus)) * times
            labels += corpus.meta["labels"] * times
        ensure(
            count == 70591 and (positions, labels) == (meta["tokens"], meta["labels"]), "training totals"
        )
        m = meta["checkpoint"]
        record = dict(
            name=name,
            sha256=m,
            pools=pool_spec(i),
            examples=count,
            steps=meta["steps"],
            positions=positions,
            labels=labels,
            replay_positions=meta["replay"],
            seconds=meta["active_s"],
            text=text_loss(name, m),
        )
        for suite, task, n in SUITES:
            suffix = "-math-" + suite
            rate = development(name, m, suffix, task + "/pass1")
            rows, cfg = scores(folder.parent / (name + suffix), task, suite)
            ensure(settings.setdefault(task, cfg) == cfg, "different evaluation settings")
            correct = sum(r["correct"] for r in rows)
            ensure(len(rows) == near["totals"][task] == n and correct / n == rate, "score mismatch")
            by_task[task].append(rows)
            record[task] = dict(
                n=n,
                correct=correct,
                invalid=sum(not r["valid"] for r in rows),
                length=float(np.mean([r["length"] for r in rows])),
            )
        records.append(record)
        print(name, record["steps"], record["positions"], *(record[t] for _, t, _ in SUITES))
    contrasts = []
    for task, rows in by_task.items():
        for clean in (False, True):
            omitted = near["excluded"][task] if clean else ()
            for key, item in effects(rows, omitted).items():
                contrasts.append(dict(parent=parent, task=task, clean=clean, effect=key, **item))
                if not clean:
                    print(task, key, item)
    out = ROOT / "audit" / "explanations"
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / (parent + ".json"),
        dict(
            parent=parent,
            shortened=shortened,
            seed=SEED,
            reps=REPS,
            excluded_digest=digest(RECEIPT),
            models=records,
            contrasts=contrasts,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=CELLS)
    analyze(parser.parse_args().parent)
