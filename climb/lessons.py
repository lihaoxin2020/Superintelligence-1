"""Reconstruct paired arithmetic and worked-solution lessons given in opposite orders."""
import json
import math

from climb.checkpoint import run_dir
from climb.explanations import H, pool_spec
from climb.fetch import ROOT
from climb.joint import development
from climb.ledger import entry
from climb.near_math import scores
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

PRACTICE = ("h-tiny-repeat", "h-tiny-fresh", "h-tiny-numbers")
FULL_FIRST = "h-full-first"
FULL_LAST = "h-full-last"
SHORT_LAST = "h-short-last"
PRACTICE_LAST = "h-practice-last"
FIELDS = ("progress/step", "progress/tokens", "progress/labels", "train/batch_examples", "optim/lr")


def lesson(name, *, retention=0.0):
    folder = run_dir(name)
    cfg = read(folder / "run.json")["config"]
    proof = entry(folder, ROOT / "audit" / "runs" / f"{name}-online.json")
    ensure(proof["status"] == "matched" and proof["method"] == "math", "unverified training")
    ensure(
        cfg["epochs"] == 1
        and cfg["seed"] == 1337
        and cfg["batch_tokens"] == 12288
        and cfg.get("retain_kl", 0.0) == retention
        and cfg["save_every"] == 2000
        and len(cfg["order_sha256"]) == 64,
        "incorrect lesson configuration",
    )
    sha = proof["checkpoint"]
    stats = dict(
        name=name,
        sha256=sha,
        parent=proof["parent"],
        source_sha256=proof["parent_checkpoint"],
        order=cfg["order_sha256"],
        lr=cfg["lr"],
        steps=proof["steps"],
        inputs=proof["tokens"],
        labels=proof["labels"],
        seconds=proof["active_s"],
        text=text_loss(name, sha),
    )
    for suffix, task, key in (("dev", "gsm8k-dev", "gsm"), ("proxy", "openmath-proxy", "proxy")):
        rows, _ = scores(run_dir(f"{name}-math-{suffix}"), task, suffix)
        score = development(name, sha, "-math-" + suffix, task + "/pass1")
        ensure(math.isclose(sum(r["correct"] for r in rows) / len(rows), score), "accuracy mismatch")
        stats[key] = score
        stats[key + "_missing"] = sum(1 - r["valid"] for r in rows)
    return stats, cfg


def match(a, b, steps_a, steps_b):
    ensure(
        {k: v for k, v in a.items() if k != "initial"} == {k: v for k, v in b.items() if k != "initial"},
        "different lesson settings or order",
    )
    ensure(a["steps"] == len(steps_a) == len(steps_b), "unmatched steps")
    for x, y in zip(steps_a, steps_b, strict=True):
        ensure(all(x[k] == y[k] for k in FIELDS), "different lesson schedule")


def compare():
    evidence = {n: lesson(n) for n in (*PRACTICE, FULL_FIRST, FULL_LAST, SHORT_LAST, PRACTICE_LAST)}
    rows = {n: entry[0] for n, entry in evidence.items()}
    winner = min(PRACTICE, key=lambda n: (-rows[n]["proxy"], -rows[n]["gsm"], rows[n]["text"], n))
    first = rows[FULL_FIRST]
    for n in (*PRACTICE, FULL_FIRST):
        ensure(
            rows[n]["parent"] == H and rows[n]["source_sha256"] == first["source_sha256"], "incorrect H01"
        )
    for parent, child in [(winner, FULL_LAST), (winner, SHORT_LAST), (FULL_FIRST, PRACTICE_LAST)]:
        ensure(
            rows[child]["parent"] == parent and rows[child]["source_sha256"] == rows[parent]["sha256"],
            "wrong predecessor",
        )
    for n, i in [(FULL_FIRST, 0), (FULL_LAST, 0), (SHORT_LAST, 3)]:
        ensure(rows[n]["lr"] == 5e-5 and evidence[n][1]["pools"] == pool_spec(i), "wrong solution pool")
    for n in (*PRACTICE, PRACTICE_LAST):
        ensure(rows[n]["lr"] == 0.0002, "wrong arithmetic rate")
    for before, after in ((FULL_FIRST, FULL_LAST), (winner, PRACTICE_LAST)):
        logs = [
            list(map(json.loads, (run_dir(n) / "metrics.jsonl").read_text().splitlines()))
            for n in (before, after)
        ]
        match(evidence[before][1], evidence[after][1], *logs)
    return dict(
        practice=winner,
        models=[rows[n] for n in (winner, FULL_FIRST, FULL_LAST, SHORT_LAST, PRACTICE_LAST)],
    )


if __name__ == "__main__":
    result = compare()
    write_json(ROOT / "audit" / "lessons.json", result)
    print(result["practice"])
    for r in result["models"]:
        print(
            r["name"],
            r["parent"],
            r["steps"],
            r["inputs"],
            r["labels"],
            round(r["seconds"], 1),
            round(r["text"], 5),
            round(r["gsm"] * 512),
            r["gsm_missing"],
            round(r["proxy"] * 1024),
            r["proxy_missing"],
        )
