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
    slots = total("rollout/slots")
    if sampled > slots or attempts > sampled:
        raise ValueError("invalid generation slots")
    rollout = total("speed/rollout_s")
    learning = total("speed/learning_s")
    if min(rollout, sampled, attempts) <= 0 or seconds + 1e-6 < rollout + learning:
        raise ValueError("invalid draw count or time")
    return dict(
        warmup=warmup,
        steps=len(events),
        attempts=attempts,
        generated=sampled,
        slots=slots,
        useful_fraction=sampled / slots,
        slot_rate=slots / rollout,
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
        and proof["metadata"] == digest(folder / "run.json")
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
                        minimum=cfg.get("minimum", cfg["width"] * cfg["draws"]),
                        seed=cfg["seed"],
                        width=cfg["width"],
                        draws=cfg["draws"],
                        lr=cfg["lr"],
                        prompt_hash=cfg["prompt_hash"],
                        **summarize(rows, warmup),
                    )
                )
    return results


def combine(seeds):
    """Pool totals at fixed draw count, without averaging percentages or per-step speeds."""
    if not seeds:
        raise ValueError("at least one timing is required")
    sums = {
        key: sum(row[key] for row in seeds)
        for key in ("attempts", "generated", "slots", "rollout_s", "learn_s", "loop_s", "learning_labels")
    }
    return dict(
        **sums,
        generated_per_s=sums["generated"] / sums["rollout_s"],
        slot_rate=sums["slots"] / sums["rollout_s"],
        useful_fraction=sums["generated"] / sums["slots"],
        attempts_per_s=sums["attempts"] / sums["loop_s"],
    )


def first_batch(a, b):
    """The first batch shares parent weights before any policy update."""
    import numpy as np

    runs = []
    mats = []
    for name in (a, b):
        folder = ROOT / "runs" / name
        run, _ = history(folder)
        cfg = run["config"]
        runs.append(cfg)
        file = folder / "actions.u16"
        proof = read(ROOT / "audit" / "runs" / (name + "-online.json"))
        if digest(file) != proof["actions"]:
            raise ValueError("altered trajectory file")
        mats.append(
            np.memmap(file, dtype="<u2", mode="r").reshape(
                cfg["steps"], cfg["width"] * cfg["draws"], cfg["limit"]
            )[0]
        )
    if runs[0]["cache"] != "bf16" or runs[1] != {**runs[0], "cache": "fp8"}:
        raise ValueError("incompatible initial draws")
    x, y = mats
    prefix = np.cumprod((x == y) & (x != 65535), axis=1).sum(1)
    return dict(
        attempts=len(x),
        first=int((x[:, 0] == y[:, 0]).sum()),
        identical=int((x == y).all(1).sum()),
        median_prefix=float(np.median(prefix)),
        mean_prefix=float(np.mean(prefix)),
    )


def compare(bf16, fp8):
    if any(not name or Path(name).name != name or name in (".", "..") for name in (bf16, fp8)):
        raise ValueError("invalid experiment")
    (a, left), (b, right) = [history(ROOT / "runs" / k) for k in (bf16, fp8)]
    if a["config"]["cache"] != "bf16" or b["config"] != {**a["config"], "cache": "fp8"}:
        raise ValueError("cache comparison requires matched runs")
    print("first batch", first_batch(bf16, fp8))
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
                    "slot_rate",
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

    return a["config"], left, right


def repeat(pairs):
    reference = None
    seen = set()
    runs = []
    for cfg, left, right in pairs:
        common = {k: v for k, v in cfg.items() if k not in ("seed", "prompt_hash")}
        if cfg["seed"] in seen or (reference is not None and reference != common):
            raise ValueError("need distinct seeds and otherwise matched experiments")
        seen.add(cfg["seed"])
        runs.append((left, right))
        reference = common
    for skip in (0, 4):
        bb, ff = [combine([summarize(r[i], skip) for r in runs]) for i in range(2)]
        print("skip", skip, "pooled BF16", bb)
        print("skip", skip, "pooled FP8", ff)
        print(
            "pooled differences",
            {
                k: ff[k] / bb[k] - 1
                for k in ("generated_per_s", "slot_rate", "attempts_per_s", "loop_s", "rollout_s")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bf16")
    parser.add_argument("fp8")
    parser.add_argument("--repeat", nargs=2, action="append", metavar=("BF16", "FP8"), default=[])
    args = parser.parse_args()
    first = compare(args.bf16, args.fp8)
    if args.repeat:
        repeat([first, *(compare(*pair) for pair in args.repeat)])
