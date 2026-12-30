"""Choose task specialists for a single parent using verified development scores only."""

import argparse
import math

from climb.checkpoint import run_dir
from climb.fetch import ROOT, SOURCES, digest, raw_path
from climb.joint import development, parent_key, verified_chain
from climb.ledger import completed
from climb.runtime import write_json
from climb.verify import ensure, read

KINDS = {"science", "math", "preference", "rejection", "rloo"}


def pick(rows):
    """Keep the selection rule independent of model names, except to resolve exact ties."""
    science = [r for r in rows if r["method"] == "science" and r["eligible"]]
    arithmetic = [r for r in rows if r["method"] != "science" and r["eligible"]]
    ensure(science and arithmetic, "both branches need eligible candidates")
    high = max(r["science"] for r in science)
    near = [r for r in science if r["science"] >= high - 0.01 - 1e-12]
    keep = min(near, key=lambda r: (r["text_delta"], -r["science"], r["name"]))
    peak = min(science, key=lambda r: (-r["science"], r["text_delta"], r["name"]))
    best = min(arithmetic, key=lambda r: (-r["proxy"], -r["gsm"], r["text_delta"], r["name"]))
    return dict(science=keep["name"], top_science=peak["name"], math=best["name"])


def family(records, base):
    """Walk only fine-tuning and policy updates. Never pool distinct pretraining parents."""
    members = {}
    for name in sorted(records):
        key = name
        chain = []
        while key != base:
            row = records.get(key)
            if not row or row["method"] not in KINDS:
                break
            ensure(key not in chain, "cycle in training runs")
            chain.append(key)
            key = parent_key({"source": row["parent"]})
        if key == base and chain:
            members[name] = list(reversed(chain))
    return members


def exclude(cfg, steps):
    if cfg["method"] != "rloo":
        return ""
    if cfg["seed"] != 1337:
        return "replication"
    if cfg["cache"] != "bf16":
        return "cache timing"
    if cfg.get("minimum") and steps == 64:
        return "compaction timing"
    return ""


def text_loss(key, checksum):
    stats = read(ROOT / "audit" / f"windows-{key}.json")
    ensure(stats["model"]["sha256"] == checksum, "text evaluation of different weights")
    parts = [
        sum(row[0] for row in block) / sum(row[1] for row in block) for block in stats["losses"].values()
    ]
    ensure(len(parts) == 4 and all(math.isfinite(v) and v > 0 for v in parts), "four text domains required")
    return sum(parts) / 4


def study(base):
    records = {r["name"]: r for r in completed()}
    if base == "released":
        checksum = digest(raw_path("released") / "model.safetensors")
        origin = dict(source=SOURCES["released"]["repo"], sha256=checksum)
    else:
        ensure(
            records[base]["method"] == "pretrain" and records[base]["status"] == "matched",
            "unverified pretraining parent",
        )
        checksum = records[base]["checkpoint"]
        origin = dict(source=base, sha256=checksum)
    before = text_loss(base, checksum)
    rows = []
    for name, line in family(records, base).items():
        folder = run_dir(name)
        record = records[name]
        cfg = read(folder / "run.json")["config"]
        method = record["method"]
        sha = record["checkpoint"]
        ensure(all(records[n]["status"] == "matched" for n in line), "missing training verification")
        ensure(verified_chain(dict(source=name, sha256=sha), origin) == len(line), "unverified ancestry")
        flags = [exclude(read(run_dir(n) / "run.json")["config"], records[n]["steps"]) for n in line]
        reason = next((v for v in flags if v), "")
        values = dict(
            name=name,
            base=base,
            url=record["url"],
            method=method,
            rate=cfg["lr"],
            sha256=sha,
            eligible=not reason,
            excluded=reason,
            stages=len(line),
            lineage=" / ".join(line),
        )
        for field in ("tokens", "labels", "replay", "generated", "active_s"):
            values[field] = sum(records[n][field] for n in line)
        after = text_loss(name, sha)
        values.update(text=after, text_delta=after - before)
        if method == "science":
            values["science"] = development(name, sha, "-dev", "science/score")
        else:
            values.update(
                gsm=development(name, sha, "-math-dev", "gsm8k-dev/pass1"),
                proxy=development(name, sha, "-math-proxy", "openmath-proxy/pass1"),
            )
        rows.append(values)
    choice = pick(rows)
    for r in rows:
        r["selected"] = r["name"] in (choice["science"], choice["math"])
        print(
            r["name"],
            r["excluded"],
            *[round(r[k], 5) for k in ("science", "gsm", "proxy", "text_delta") if k in r],
        )
    print("selected", choice)
    return dict(base=base, parent=checksum, text=before, selection=choice, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    decision = study(args.base)
    if args.save:
        folder = ROOT / "audit" / "shortlist"
        folder.mkdir(exist_ok=True, parents=True)
        write_json(folder / (args.base + ".json"), decision)
