"""Describe exact-answer transitions between two checkpoints on every development question."""
from functools import cache
import json

from climb.fetch import digest

STATES = ("missing", "wrong", "correct")
SETS = {"mathdev": ("dev", "gsm8k-dev"), "mathproxy": ("proxy", "openmath-proxy")}


def outcome(row):
    if row["valid"] not in (0, 1) or row["correct"] not in (0, 1) or row["correct"] > row["valid"]:
        raise ValueError("inconsistent answer")
    return STATES[row["valid"] + row["correct"]]


def transitions(left, right):
    if len(left) != len(right) or not len(left):
        raise ValueError("matched item counts required")
    table = {f"{a}_to_{b}": 0 for a in STATES for b in STATES}
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        if x["id"] != i or y["id"] != i:
            raise ValueError("different item order")
        table[f"{outcome(x)}_to_{outcome(y)}"] += 1
    a = table["missing_to_correct"] - table["correct_to_missing"]
    b = table["wrong_to_correct"] - table["correct_to_wrong"]
    return dict(questions=len(left), **table, net_missing=a, net_wrong=b, net_correct=a + b)


def read(path):
    return json.loads(path.read_text())


def checked_scores(root, folder, task, suite):
    info = read(root / "audit" / "evaluations" / (folder.name + "-online.json"))
    config = read(folder / "run.json")["config"]
    if not (
        info["suite"] == config["suite"] == suite
        and info["sha256"] == config["model"]["sha256"]
        and info["evaluator"] == config["evaluator"]
        and info["metrics"] == digest(folder / "metrics.jsonl")
    ):
        raise ValueError("changed run or evaluator")
    path = folder / (task + ".json")
    if info["predictions"][task] != digest(path):
        raise ValueError("predictions changed after verification")
    settings = {k: v for k, v in config.items() if k not in ("model", "commit")}
    # The first GSM8K development receipt predates the separate OpenMath split.
    if suite != "proxy":
        settings.setdefault("proxy", None)
    return read(path), settings


def records(root, effects):
    @cache
    def checked(key, task, suite):
        return checked_scores(root, root / "runs" / key, task, suite)

    pairs = sorted(
        {(r["measure"], r["reference"], r["candidate"]) for r in effects if r["measure"] in SETS}
    )
    results = []
    for measure, before, after in pairs:
        suite, task = SETS[measure]
        suffix = "-math-" + suite
        for name in (before, after):
            if not name.endswith(suffix) or "/" in name or "\\" in name:
                raise ValueError("expected a development evaluation")
        if not all(
            (root / "audit" / "evaluations" / (n + "-online.json")).is_file() for n in (before, after)
        ):
            continue
        x, a = checked(before, task, suite)
        y, b = checked(after, task, suite)
        if a != b:
            raise ValueError("different development settings")
        results.append(
            dict(
                reference=before.removesuffix(suffix),
                candidate=after.removesuffix(suffix),
                task=task,
                **transitions(x, y),
            )
        )
    return results
