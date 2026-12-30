"""Prepare the separate longer-budget data and audit every final input position."""

import argparse
import json

import numpy as np

from climb.audit import audit, exact_hits, index_prompts
from climb.check_math import targets
from climb.fetch import ROOT, digest
from climb.math_proxy import PROXY
from climb.mix import DATA, pack, quotas
from climb.prepare import tokenizer
from climb.runtime import write_json

# Percent of input positions within each phase. Never treat these as document weights.
SCHEDULE = (
    dict(
        fineweb_edu=37,
        fineweb_dedup=12,
        finemath4=9,
        finemath=5,
        cosmo2=10,
        cosmopedia=3,
        stackv2_edu=9,
        wiki=5,
        openwebmath=3,
        algebraic=1,
        pes2o=2,
        arxiv=1,
        stackexchange=1.5,
        code_reasoning=1.5,
    ),
    dict(
        fineweb_edu=22,
        fineweb_dedup=8,
        finemath4=25,
        finemath=5,
        cosmo2=6,
        cosmopedia=1,
        stackv2_edu=8,
        wiki=3,
        openwebmath=6,
        code_reasoning=5,
        nemotron_code=2,
        procedural=4,
        nemotron_math=3,
        natural_reasoning=1,
        nemotron_science=1,
    ),
)


def requirements(total):
    first = total * 7 // 10
    parts = [quotas(w, n) for w, n in zip(SCHEDULE, (first, total - first), strict=True)]
    return {k: sum(p.get(k, 0) for p in parts) for k in sorted(set().union(*parts))}


def build(total, seed):
    source = DATA / "extended"
    shortages = {}
    for key, needed in requirements(total).items():
        manifest = source / "pools" / key / "manifest.json"
        available = json.loads(manifest.read_text())["tokens"] if manifest.exists() else 0
        if needed > available:
            shortages[key] = needed - available
    if shortages:
        raise ValueError(f"insufficient pool sizes before cross-source deduplication: {shortages}")
    return pack("extended", total, seed, schedule=SCHEDULE, source_dir=source)


def check(recipe, total, seed):
    folder = DATA / f"{recipe}-{total}-{seed}"
    tok = tokenizer()
    audit(recipe, total, seed, index_prompts(tok))
    dest = ROOT / "audit" / folder.name
    main = json.loads((dest / "summary.json").read_text())
    # Independently search all held-out math questions, including the two development sets.
    raw = np.memmap(folder / "train.u16", mode="r", dtype="<u2")
    hits = exact_hits(raw[:-1], *targets(tok), block=2**22)
    write_json(dest / "math-overlap.json", dict(sha256=main["sha256"], proxy=digest(PROXY), hits=hits))
    print("math prompt scan", len(hits), "matches", flush=True)
    if hits or any(key.endswith("/long") for key in main["full_prompt_matches"]):
        raise ValueError("prompt overlap requires review before starting a new run")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=2_500_000_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--check-only", metavar="RECIPE")
    args = ap.parse_args()
    if not args.check_only:
        build(args.tokens, args.seed)
    check(args.check_only or "extended", args.tokens, args.seed)
