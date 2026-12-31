"""Match the arithmetic training budget with integer repeats of three existing question sets."""

import argparse
import itertools
from fractions import Fraction

from climb.checkpoint import run_dir
from climb.fetch import ROOT
from climb.lessons import H, lesson
from climb.runtime import write_json
from climb.verify import ensure, read

COMMON = {"equations": 2, "agreed": 1, "rephrased_equations": 1}
SOURCE = "h-tiny-plain"
START = "h-math-common"
REPEATED = "h-math-repeats"


def totals(datasets, counts):
    def total(key):
        return sum(datasets[name][key] * count for name, count in counts.items())

    examples = total("records")
    return dict(inputs=total("tokens") - examples, labels=total("labels"), examples=examples)


def closest(datasets, target):
    """Choose using training counts alone. Use exact arithmetic to break close ties."""

    def score(counts):
        used = totals(datasets, dict(zip(COMMON, counts, strict=True)))
        relative = [Fraction(abs(used[k] - target[k]), target[k]) for k in ("inputs", "labels")]
        return max(relative), sum(relative), counts

    box = itertools.product(*(range(n, 13) for n in COMMON.values()))
    return dict(zip(COMMON, min(box, key=score), strict=True))


def pools(counts):
    return ",".join(k if count == 1 else f"{k}*{count}" for k, count in counts.items())


def proposal():
    cfg = read(run_dir(SOURCE) / "run.json")["config"]
    ensure(
        cfg["initial"]["source"] == H
        and cfg["repetitions"] == dict(COMMON, tiny_plain=1)
        and cfg["pools"] == pools(cfg["repetitions"]),
        "unexpected target",
    )
    target = totals(cfg["datasets"], cfg["repetitions"])
    spent = read(ROOT / "audit" / "runs" / (SOURCE + "-online.json"))
    ensure(
        (target["inputs"], target["labels"], target["examples"])
        == (spent["tokens"], spent["labels"], spent["examples"]),
        "training totals changed",
    )
    best = closest(cfg["datasets"], target)
    return cfg, {START: COMMON, REPEATED: best, SOURCE: cfg["repetitions"]}


def check(cfg, counts):
    changing = {"datasets", "pools", "steps", "repetitions", "order_sha256"}
    fixed = {k: v for k, v in cfg.items() if k not in changing}
    results = []
    for name, reps in counts.items():
        row, info = lesson(name)
        ensure({k: v for k, v in info.items() if k not in changing} == fixed, "changed arithmetic settings")
        ensure(info["repetitions"] == reps and info["pools"] == pools(reps), "wrong repeats")
        ensure(info["datasets"] == {k: cfg["datasets"][k] for k in reps}, "wrong data")
        expected = totals(cfg["datasets"], reps)
        ensure(all(row[k] == expected[k] for k in ("inputs", "labels")), "wrong token budget")
        proof = read(ROOT / "audit" / "runs" / (name + "-online.json"))
        ensure(proof["examples"] == expected["examples"], "wrong question count")
        results.append(dict(row, examples=expected["examples"], pools=info["pools"]))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    cfg, counts = proposal()
    for n, c in counts.items():
        print(n, pools(c), totals(cfg["datasets"], c))
    if args.check:
        results = check(cfg, counts)
        write_json(ROOT / "audit" / "practice_budget.json", results)
        for r in results:
            print(
                r["name"],
                r["steps"],
                round(r["seconds"], 1),
                round(r["text"], 5),
                round(512 * r["gsm"]),
                round(1024 * r["proxy"]),
            )
