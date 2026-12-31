"""Paired uncertainty over the same questions and text blocks at two fixed initializations."""

import argparse
from itertools import combinations
import numpy as np

from climb.choices import HEADLINE, SCIENCE
from climb.fetch import ROOT, digest
from climb.paired import average, interval, paired_nll, windows
from climb.runtime import DEV, write_json
from climb.verify import ensure, read

RUNS = {
    "a": ("si1", "baseline"),
    "b": ("token", "quota"),
    "c": ("curated", "curated-clean"),
}
SEEDS = (1337, 7331)


def paired_decisions(before, after, rng, reps):
    """One paired correctness difference per item per seed, with seeds kept together."""
    a, b = np.asarray(before), np.asarray(after)
    ensure(a.shape == b.shape and a.ndim == 2 and a.shape[0] == 2 and a.shape[1] > 0, "paired dimensions")
    ensure(np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all(), "binary outcomes")
    delta = b.astype("int64") - a.astype("int64")
    n = a.shape[1]
    hist = np.bincount(delta.sum(axis=0) + 2, minlength=5)
    samples = rng.multinomial(n, hist / n, size=reps) @ np.arange(-2, 3) / (2 * n)
    both = np.all(delta != 0, axis=0)
    result = dict(
        **interval(samples, delta.mean()),
        n=n,
        reference=float(a.mean()),
        candidate=float(b.mean()),
        first_seed=float(delta[0].mean()),
        second_seed=float(delta[1].mean()),
        gain_both=int((delta.sum(axis=0) == 2).sum()),
        loss_both=int((delta.sum(axis=0) == -2).sum()),
        opposite=int((both & (delta.sum(axis=0) == 0)).sum()),
        one_flip=int(np.sum((delta != 0).sum(axis=0) == 1)),
        neither=int(np.sum((delta == 0).all(axis=0))),
    )
    return result, samples


def mean_blocks(pair):
    a, b = (np.asarray(x, dtype=np.float64) for x in pair)
    ensure(a.shape == b.shape and a.ndim == 2 and a.shape[1] == 2, "paired text blocks")
    ensure(np.array_equal(a[:, 1], b[:, 1]), "different label counts")
    return (a + b) / 2


def load_arm(key):
    tag, recipe = RUNS[key]
    return load_pair([f"{key}0{i}-{tag}-73m-500m" for i in (1, 2)], recipe, 72_903_699)


def load_pair(names, recipe, parameters):
    result = []
    for name, seed in zip(names, SEEDS, strict=True):
        folder = ROOT / "runs" / name
        run = read(folder / "run.json")
        info = run["config"]
        verify = read(ROOT / "audit" / "runs" / f"{name}-online.json")
        ensure(
            verify["wandb"]["matched"] == 3815 and verify["wandb"]["id"] == run["id"], "training history"
        )
        ensure(
            verify["metadata"] == digest(folder / "run.json")
            and verify["metrics"] == digest(folder / "metrics.jsonl"),
            "changed training run",
        )
        ensure(
            info["seed"] == seed and info["recipe"] == recipe and info["tokens"] == 500_000_000,
            "training arm",
        )
        ensure(
            info["parameters"] == parameters
            and info["data_seed"] == 1337
            and info["data_hash"]
            == read(ROOT / "audit" / f"{recipe}-500000000-1337" / "summary.json")["sha256"],
            "model or data mismatch",
        )
        dev = name + "-dev"
        eval_receipt = read(ROOT / "audit" / "evaluations" / (dev + "-online.json"))
        sha = verify["sha256"]
        ensure(eval_receipt["sha256"] == sha and eval_receipt["suite"] == "dev", "evaluation lineage")
        ensure((ROOT / "audit" / f"windows-{name}.json").is_file(), "requires prior text audit")
        ensure(read(folder / "complete.json")["checkpoint_sha256"] == sha, "model digest")
        blocks = windows(name)
        data = {}
        for task in SCIENCE:
            path = ROOT / "runs" / dev / f"{task}.json"
            ensure(digest(path) == eval_receipt["predictions"][task], "score digest")
            data[task] = read(path)
        result.append(
            dict(name=name, blocks=blocks, questions=data, sha256=sha, evaluator=eval_receipt["evaluator"])
        )
    return result


def analyze(left, right, reps=10000, seed=31577):
    rng = np.random.default_rng(seed)
    runs = left + right
    ensure(len({r["evaluator"] for r in runs}) == 1, "scoring versions")
    results, draws = {}, {}
    for task in SCIENCE:
        samples = [r["questions"][task] for r in runs]
        identities = [[(i["id"], i["gold"]) for i in rows] for rows in samples]
        ensure(all(ids == identities[0] for ids in identities), "different item order or labels")
        correct = [[i[HEADLINE[task]] for i in rows] for rows in samples]
        results[task], draws[task] = paired_decisions(correct[:2], correct[2:], rng, reps)
    results["science"] = average(results, draws, SCIENCE)
    for key in DEV:
        x, y = [mean_blocks([r["blocks"][key] for r in pair]) for pair in (left, right)]
        results[key], draws[key] = paired_nll(x, y, rng, reps)
    results["mean"] = average(results, draws, DEV)
    return dict(reps=reps, seed=seed, models={r["name"]: r["sha256"] for r in runs}, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", choices=sorted(RUNS), nargs="+", default=list(RUNS))
    args = ap.parse_args()
    arms = {k: load_arm(k) for k in sorted(set(args.arms))}
    ensure(len(arms) >= 2, "choose two or more arms")
    out = ROOT / "audit" / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    for a, b in combinations(arms, 2):
        info = analyze(arms[a], arms[b])
        write_json(out / f"{b}-vs-{a}.json", dict(reference=a, candidate=b, **info))
        print(b, "vs", a, info["results"]["mean"], info["results"]["science"])
