"""Development-only paired scores for prompts with and without visible fractional quantities."""

import argparse
import re

import numpy as np

from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.math_eval import questions
from climb.near_math import scores
from climb.paired import interval, paired_accuracy
from climb.runtime import write_json
from climb.verify import ensure

PATTERN = re.compile(
    r"(?:\d*\.\d+|\d+\s*[/⁄]\s*\d+|[%¼½¾⅓⅔⅛⅜⅝⅞]|\b(?:percent(?:age)?s?|per\s+cent|half|halves|quarters?|one[ -]third|two[ -]thirds)\b)",
    re.I,
)
TASKS = {"dev": "gsm8k-dev", "proxy": "openmath-proxy"}
SEED = 81109


def fractional(text):
    return bool(PATTERN.search(text))


def breakdown(items, left, right, *, reps=10000):
    ensure(len(items) == len(left) == len(right) > 0, "wrong question count")
    rng = np.random.default_rng(SEED)
    groups = {"mentioned": [], "other": []}
    for i, ((question, _), a, b) in enumerate(zip(items, left, right, strict=True)):
        ensure(
            a["id"] == b["id"] == i and a["correct"] in (0, 1) and b["correct"] in (0, 1),
            "prediction order",
        )
        groups["mentioned" if fractional(question) else "other"].append(i)
    results = {}
    samples = {}
    for key, ids in groups.items():
        ensure(ids, "empty question group")
        a, b = [[r[i]["correct"] for i in ids] for r in (left, right)]
        effect, draws = paired_accuracy(a, b, rng, reps)
        results[key] = {**effect, "reference_correct": sum(a), "candidate_correct": sum(b)}
        samples[key] = draws
    change = results["mentioned"]["delta"] - results["other"]["delta"]
    results["interaction"] = interval(samples["mentioned"] - samples["other"], change)
    return results


def compare(reference, candidate):
    record = dict(
        reference=reference,
        candidate=candidate,
        pattern=PATTERN.pattern,
        seed=SEED,
        reps=10000,
        results={},
        inputs={},
    )
    for suite, task in TASKS.items():
        folders = [run_dir(x + "-math-" + suite) for x in (reference, candidate)]
        (a, settings), (b, other) = [scores(f, task, suite) for f in folders]
        ensure(settings == other, "different math settings")
        values = breakdown(questions(task), a, b)
        record["inputs"][task] = [digest(f / (task + ".json")) for f in folders]
        record["results"][task] = values
        print(task, values)
    folder = ROOT / "audit" / "fractions"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / (candidate + "-vs-" + reference + ".json"), record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference")
    p.add_argument("candidate")
    compare(**vars(p.parse_args()))
