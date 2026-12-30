"""Compare online learning runs at fixed numbers of questions and draws."""
import argparse
import json
from pathlib import Path

from climb.fetch import ROOT, digest


def read(path):
    return json.loads(path.read_text())


def summarize(rows, warmup=0):
    if not 0 <= warmup < len(rows):
        raise ValueError("warmup contains all observations")
    seconds = rows[-1]["time/loop_s"] - (rows[warmup - 1]["time/loop_s"] if warmup else 0.0)
    events = rows[warmup:]

    def total(key):
        return sum(r[key] for r in events)

    attempts = total("rollout/batch")
    sampled = total("rollout/generated")
    rollout = total("speed/rollout_s")
    learning = total("speed/learning_s")
    if min(rollout, sampled, attempts) <= 0 or seconds + 1e-6 < rollout + learning:
        raise ValueError("invalid draw count or time")
    return dict(
        warmup=warmup,
        steps=len(events),
        attempts=attempts,
        generated=sampled,
        mean_length=sampled / attempts,
        valid=total("rollout/valid") / attempts,
        success=total("rollout/rewarded") / attempts,
        mixed=total("rollout/mixed"),
        learning_positions=total("train/positions"),
        learning_labels=total("train/response_tokens"),
        rollout_s=rollout,
        learn_s=learning,
        loop_s=seconds,
        generated_per_s=sampled / rollout,
        attempts_per_s=attempts / seconds,
        peak_live_gib=max(r["speed/peak_allocated_gib"] for r in events),
        peak_reserved_gib=max(r["speed/peak_reserved_gib"] for r in events),
    )


def history(folder):
    proof = read(ROOT / "audit" / "runs" / (folder.name + "-online.json"))
    run = read(folder / "run.json")
    cfg = run["config"]
    metrics = folder / "metrics.jsonl"
    events = list(map(json.loads, metrics.read_text().splitlines()))
    if not (
        proof["wandb"]["id"] == run["id"]
        and proof["wandb"]["matched"] == len(events) == cfg["steps"]
        and proof["metrics"] == digest(metrics)
        and proof["cache"] == cfg["cache"]
        and cfg["method"] == "rloo"
        and proof["sha256"] == read(folder / "complete.json")["checkpoint_sha256"]
    ):
        raise ValueError("policy audit mismatch")
    return run, events


def verified():
    results = []
    for file in sorted((ROOT / "audit" / "runs").glob("*-online.json")):
        receipt = read(file)
        if "actions" not in receipt:
            continue
        name = receipt["name"]
        run, rows = history(ROOT / "runs" / name)
        cfg = run["config"]
        for warmup in (0, 4):
            if len(rows) > warmup:
                results.append(
                    dict(
                        name=name,
                        url=run["url"],
                        parent=receipt["source"],
                        cache=cfg["cache"],
                        seed=cfg["seed"],
                        width=cfg["width"],
                        draws=cfg["draws"],
                        lr=cfg["lr"],
                        prompt_hash=cfg["prompt_hash"],
                        **summarize(rows, warmup),
                    )
                )
    return results


def compare(bf16, fp8):
    if any(not name or Path(name).name != name or name in (".", "..") for name in (bf16, fp8)):
        raise ValueError("invalid experiment")
    (a, left), (b, right) = [history(ROOT / "runs" / k) for k in (bf16, fp8)]
    if a["config"]["cache"] != "bf16" or b["config"] != {**a["config"], "cache": "fp8"}:
        raise ValueError("cache comparison requires matched runs")
    for warmup in (0, 4):
        ref, trial = [summarize(v, warmup) for v in (left, right)]
        print("BF16", ref)
        print("FP8", trial)
        print(
            "fractional change",
            {
                k: trial[k] / ref[k] - 1
                for k in (
                    "generated_per_s",
                    "rollout_s",
                    "learn_s",
                    "loop_s",
                    "attempts_per_s",
                    "mean_length",
                )
                if ref[k]
            },
        )
        print(
            "FP8 faster in",
            sum(
                f["speed/step_s"] < r["speed/step_s"]
                for r, f in zip(left[warmup:], right[warmup:], strict=True)
            ),
            "of",
            ref["steps"],
            "steps",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16")
    parser.add_argument("fp8")
    args = parser.parse_args()
    compare(args.bf16, args.fp8)
