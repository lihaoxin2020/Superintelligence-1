"""Compare the three joint checkpoints on verified development measurements only."""

import argparse
import json
import math

from climb.checkpoint import run_dir
from climb.fetch import ROOT, SOURCES, digest
from climb.runtime import write_json
from climb.verify import ensure, read

WEIGHTS = (0.25, 0.5, 0.75)


def development(name, checksum, suffix, metric):
    """Read an already verified journal. Never requests a test evaluation."""
    keys = {
        "-dev": ("science/score", 1869),
        "-math-dev": ("gsm8k-dev/pass1", 512),
        "-math-proxy": ("openmath-proxy/pass1", 1024),
    }
    ensure(suffix in keys and metric == keys[suffix][0], "unexpected development score")
    folder = run_dir(name + suffix)
    receipt = read(ROOT / "audit" / "evaluations" / (folder.name + "-online.json"))
    run = read(folder / "run.json")
    path = folder / "metrics.jsonl"
    ensure(
        receipt["sha256"] == checksum
        and receipt["model"] == name
        and receipt["suite"] == ("proxy" if suffix.endswith("proxy") else "dev")
        and sum(receipt["counts"].values()) == keys[suffix][1]
        and receipt["wandb"]["id"] == run["id"]
        and receipt["metrics"] == digest(path),
        "changed development measurement",
    )
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    values = [row[metric] for row in rows if metric in row]
    ensure(len(values) == 1 and 0 <= values[0] <= 1, "invalid development metric")
    return values[0]


def parent_key(ref):
    return "released" if ref["source"] == SOURCES["released"]["repo"] else ref["source"]


def verified_chain(ref, base):
    """All fitted checkpoints on the path back to the same parent must have online receipts."""
    seen = set()
    while ref["sha256"] != base["sha256"]:
        name = parent_key(ref)
        ensure(name != "released" and name not in seen, "wrong ancestor or cycle")
        seen.add(name)
        receipt = read(ROOT / "audit" / "runs" / (name + "-online.json"))
        card = read(run_dir(name) / "complete.json")
        ensure(
            "source" in card and receipt["sha256"] == ref["sha256"] == card["checkpoint_sha256"],
            "wrong specialist checkpoint",
        )
        ensure(receipt["source"] == parent_key(card["source"]), "wrong specialist source")
        ref = card["source"]
    ensure(parent_key(ref) == parent_key(base) and seen, "wrong specialist base")
    return len(seen)


def read_model(name):
    folder = run_dir(name)
    receipt = read(ROOT / "audit" / "blends" / (name + "-online.json"))
    run = read(folder / "run.json")
    cfg = run["config"]
    base = parent_key(cfg["base"])
    checksum = receipt["sha256"]
    ensure(
        receipt["config"] == digest(folder / "run.json")
        and receipt["wandb"]["id"] == run["id"]
        and checksum == digest(folder / "latest.pt"),
        "blend has changed",
    )
    row = dict(
        name=name,
        base=base,
        sha256=checksum,
        url=run["url"],
        parameters=cfg["parameters"],
        science=development(name, checksum, "-dev", "science/score"),
        gsm=development(name, checksum, "-math-dev", "gsm8k-dev/pass1"),
        proxy=development(name, checksum, "-math-proxy", "openmath-proxy/pass1"),
    )
    ensure(len(cfg["components"]) == 2, "expected two specialists")
    for member in cfg["components"]:
        ref = member["checkpoint"]
        source = ref["source"]
        check = read(ROOT / "audit" / "runs" / (source + "-online.json"))
        depth = verified_chain(ref, cfg["base"])
        if ref["stage"] == "science":
            row.update(
                science_source=source,
                science_stages=depth,
                weight=member["weight"],
                original_science=development(source, check["sha256"], "-dev", "science/score"),
            )
        else:
            ensure(ref["stage"] in {"math", "preference", "rejection", "rloo"}, "unknown specialist")
            ensure(member["weight"] == 1.0, "math scale")
            row.update(
                math_source=source,
                math_stages=depth,
                original_proxy=development(source, check["sha256"], "-math-proxy", "openmath-proxy/pass1"),
                original_gsm=development(source, check["sha256"], "-math-dev", "gsm8k-dev/pass1"),
            )
    ensure("science_source" in row and "math_source" in row, "need science and math")
    text = read(ROOT / "audit" / "pairs" / f"{name}-vs-{base}-text.json")
    ensure(text["candidate"] == name and text["reference"] == base, "text pairing")
    delta = text["results"]["mean"]
    row.update(
        text=delta["candidate"], text_delta=delta["delta"], text_low=delta["low"], text_high=delta["high"]
    )
    for key, sha, metric in ((base, cfg["base"]["sha256"], "reference"), (name, checksum, "candidate")):
        scores = read(ROOT / "audit" / f"windows-{key}.json")
        ensure(scores["model"]["sha256"] == sha, "changed text weights")
        averages = [
            sum(x for x, _ in domain) / sum(y for _, y in domain) for domain in scores["losses"].values()
        ]
        ensure(len(averages) == 4 and math.isclose(sum(averages) / 4, delta[metric]), "text mismatch")
    return row


def choose(rows):
    ensure(
        len(rows) == len(WEIGHTS) and tuple(sorted(r["weight"] for r in rows)) == WEIGHTS,
        "missing coefficient",
    )
    for field in (
        "base",
        "parameters",
        "science_source",
        "math_source",
        "original_science",
        "original_gsm",
        "original_proxy",
    ):
        ensure(len({r[field] for r in rows}) == 1, f"inconsistent {field}")
    pilots = []
    for r in sorted(rows, key=lambda x: x["weight"]):
        for m in ("gsm", "proxy", "science", "original_gsm", "original_proxy", "original_science"):
            ensure(0 <= r[m] <= 1, "invalid accuracy")
        ensure(math.isfinite(r["text"]) and r["text"] > 0, "invalid mean text loss")
        s = r["science"] - r["original_science"]
        p = r["proxy"] - r["original_proxy"]
        pilots.append(dict(**r, science_delta=s, proxy_delta=p, deficit=max(0.0, -s, -p)))
    winner = min(pilots, key=lambda x: (x["deficit"], x["text"], x["weight"]))
    return [dict(**r, chosen=r["name"] == winner["name"]) for r in pilots]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs=3)
    rows = choose([read_model(n) for n in parser.parse_args().names])
    for r in rows:
        print(
            r["name"],
            "chosen" if r["chosen"] else "",
            {k: round(r[k], 5) for k in ("science", "gsm", "proxy", "text_delta", "deficit")},
        )
    directory = ROOT / "audit" / "joint"
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / (rows[0]["base"] + ".json"), rows)
