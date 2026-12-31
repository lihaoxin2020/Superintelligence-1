"""Match every saved training run to its final checkpoint, local journal and W&B verification."""

import argparse
import json
import math

from climb.fetch import ROOT, digest


def read(path):
    return json.loads(path.read_text())


def require(ok, name, message):
    if not ok:
        raise ValueError(f"{name}: {message}")


def entry(folder, receipt, weights=False):
    name = folder.name
    run_file = folder / "run.json"
    run = read(run_file)
    cfg = run["config"]
    result = read(folder / "complete.json")
    journal = folder / "metrics.jsonl"
    sha = result["checkpoint_sha256"]
    if weights:
        require(digest(folder / "latest.pt", release=True) == sha, name, "changed checkpoint")
    history = list(map(json.loads, journal.read_text().splitlines()))
    n = len(history)
    require(n == cfg["steps"] == result["progress/step"] > 0, name, "wrong step count")
    require(all(r["progress/step"] == i for i, r in enumerate(history, 1)), name, "step order")
    require(all(result[k] == v for k, v in history[-1].items() if k != "utc"), name, "last row")
    method = cfg.get("method", "pretrain")
    active = sum(r["speed/step_s"] for r in history)
    labels = sum(r["train/labels"] for r in history) if method == "pretrain" else result["progress/labels"]
    prior = result.get("source", {})
    row = dict(
        name=name,
        run_id=run["id"],
        url=run["url"],
        method=method,
        seed=cfg.get("seed"),
        parameters=cfg["parameters"],
        steps=n,
        tokens=result["progress/tokens"],
        labels=labels,
        replay=result.get("progress/replay_positions", 0),
        generated=result.get("progress/generated", 0),
        active_s=active,
        checkpoint=sha,
        parent=prior.get("source"),
        parent_checkpoint=prior.get("sha256"),
        metadata=digest(run_file),
        journal=digest(journal),
        status="pending",
        matched=0,
        scalars=0,
    )
    if not receipt.exists():
        return row
    audit = read(receipt)
    remote = audit["wandb"]
    require(audit["name"] == name and audit["sha256"] == sha, name, "receipt checkpoint")
    require(remote["id"] == run["id"] and remote["url"] == run["url"], name, "different W&B run")
    require(
        remote["state"] == "finished" and remote["matched"] == audit["steps"] == n,
        name,
        "incomplete verification",
    )
    for k in ("tokens", "labels", "parameters"):
        require(audit[k] == row[k], name, f"{k} mismatch")
    require(math.isclose(active, audit["train_seconds"]), name, "timing mismatch")
    if "metadata" not in audit or "metrics" not in audit or "config_keys" not in remote:
        return row
    require(remote["config_keys"] == sorted(cfg), name, "incomplete configuration check")
    require(
        audit["metadata"] == row["metadata"] and audit["metrics"] == row["journal"],
        name,
        "configuration or journal changed since verification",
    )
    keys = set(remote["keys"])
    events = remote["events"]
    expected = set(keys)
    for event in events.values():
        fields = set(event["keys"]) - {"progress/step", "progress/tokens"}
        require(not fields.intersection(expected) and fields, name, "overlapping event fields")
        require(sum(fields.issubset(item) for item in history) == event["matched"], name, "event count")
        expected.update(fields)
    require(all(keys.issubset(item) for item in history), name, "incomplete per-step data")
    require(set.union(*(set(r) for r in history)) - {"utc"} == expected, name, "unchecked measurements")
    row.update(
        status="matched",
        matched=n,
        scalars=sum(len(set(item) - {"utc"}) for item in history),
        receipt=digest(receipt),
        omitted_empty_maps=",".join(remote.get("omitted_empty_maps", ())),
        covered_s=remote["device"].get("covered_s"),
        gpu_kwh=remote["device"].get("gpu_kwh"),
    )
    return row


def completed(root=ROOT, *, strict=False, weights=False):
    rows = []
    seen = set()
    for path in sorted((root / "runs").glob("*/complete.json")):
        result = read(path)
        folder = path.parent
        if "checkpoint_sha256" not in result or "train/loss" not in result:
            continue
        # Exclude only an explicitly marked local restart unit test, never an offline research run.
        if (folder / "training.json").exists():
            training = read(folder / "training.json")
            if training["dataset"].get("label") == "unit-test-only":
                require(
                    training["args"].get("wandb") == "disabled"
                    and read(folder / "run.json")["url"] is None,
                    folder.name,
                    "test fixture registered as training",
                )
                continue
        record = entry(folder, root / "audit" / "runs" / (folder.name + "-online.json"), weights)
        require(record["run_id"] not in seen, folder.name, "repeated W&B run")
        if strict:
            require(
                record["status"] == "matched", folder.name, "verify with python -m climb.verify --online"
            )
        rows.append(record)
        seen.add(record["run_id"])
    if strict and not rows:
        raise ValueError("no completed training runs")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", action="store_true", help="Recompute all final checkpoint digests")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Require up-to-date verification of every completed training run",
    )
    args = ap.parse_args()
    entries = completed(weights=args.weights, strict=args.strict)
    print(sum(r["status"] == "matched" for r in entries), "of", len(entries), "saved training runs")
    print(sum(r["matched"] for r in entries), "of", sum(r["steps"] for r in entries), "steps checked")
    print(sum(r["scalars"] for r in entries), "logged values checked")
    for item in entries:
        if item["status"] != "matched":
            print("pending", item["name"])
