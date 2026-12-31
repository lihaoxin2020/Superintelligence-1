"""Repeat the tuned 500M comparisons at a second initialization, holding data fixed."""

import argparse
import math

import numpy as np

from climb.choices import SCIENCE
from climb.fetch import ROOT
from climb.report import journal
from climb.runtime import DEV, write_json
from climb.seed_pairs import SEEDS, analyze, load_arm, load_pair
from climb.verify import ensure, read

PAIRS = {
    "extended": ("k01-mix-73m-500m", "k02-mix-73m-500m"),
    "rates": ("g08-rates-73m-500m", "g11-rates-73m-500m"),
    "routed": ("g09-routed-73m-500m", "g12-routed-73m-500m"),
}
CONTRASTS = (("a", "extended"), ("b", "rates"), ("rates", "routed"), ("routed", "extended"))


def matched_settings(configs, training, routed):
    """Only initialization can differ within a tuned pair."""
    for group in (configs, training):
        left, right = group
        ensure((left["seed"], right["seed"]) == SEEDS, "wrong seeds")
        ensure(dict(left, seed=right["seed"]) == right, "different training settings")
    c = configs[0]
    ensure(
        (c["lr"], c["muon_lr"], c["micro"], c["accumulation"]) == (0.0048, 0.0024, 16, 4)
        and c["attn_res_blocks"] == 5 * routed
        and c["dynamic_muon"]
        and c.get("pack_projections", False) is routed
        and c.get("route_kernel", False) is routed
        and not c.get("row_order"),
        "tuned execution path",
    )


def tuned_pair(key):
    names = PAIRS[key]
    routed = key != "rates"
    recipe = "extended" if key == "extended" else "quota"
    models = load_pair(names, recipe, 72_903_699 + routed * 41_984)
    folders = [ROOT / "runs" / name for name in names]
    matched_settings(
        [read(p / "run.json")["config"] for p in folders],
        [read(p / "training.json")["config"] for p in folders],
        routed,
    )
    steps = [
        [
            (r["progress/step"], r["progress/tokens"], r["train/labels"], r["optim/lr"], r["optim/muon_lr"])
            for r in journal(p)
        ]
        for p in folders
    ]
    ensure(len(steps[0]) == 3815 and steps[0] == steps[1], "different targets or schedule")
    return models


def summarize(left, right, reps=10000):
    """Pool one change per evaluation item and retain each single-seed effect."""
    result = analyze(left, right, reps=reps)
    effects = result["results"]
    for i, field in enumerate(("first_seed", "second_seed")):
        for domain in DEV:
            scores = []
            for group in (left, right):
                nll, count = np.sum(group[i]["blocks"][domain], axis=0)
                scores.append(nll / count)
            effects[domain][field] = float(scores[1] - scores[0])
        for name, units in (("mean", DEV), ("science", SCIENCE)):
            effects[name][field] = float(np.mean([effects[k][field] for k in units]))
    for item in effects.values():
        midpoint = (item["first_seed"] + item["second_seed"]) / 2
        ensure(math.isclose(midpoint, item["delta"], abs_tol=1e-10), "different pooled score")
    return result


def run(through):
    stages = list(PAIRS)
    active = stages[: stages.index(through) + 1]
    arms = {k: tuned_pair(k) for k in active}
    arms.update(a=load_arm("a"), b=load_arm("b"))
    out = ROOT / "audit" / "seeds"
    out.mkdir(parents=True, exist_ok=True)
    for a, b in CONTRASTS:
        if a in arms and b in arms:
            result = summarize(arms[a], arms[b])
            write_json(out / f"{b}-vs-{a}.json", dict(reference=a, candidate=b, **result))
            print(a, b, result["results"]["mean"], result["results"]["science"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=list(PAIRS), default="routed")
    run(parser.parse_args().through)
