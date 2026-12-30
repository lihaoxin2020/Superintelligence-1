"""Build a deterministic raw uint16 stream and record realized per-source counts."""
import argparse
import json
import random
from collections import Counter

import numpy as np

from climb.fetch import ROOT, digest
from data import PHASE_1, PHASE_2

DATA = ROOT / "corpus"
EOS = 32000
DOCUMENT_MIX = (PHASE_1, PHASE_2)
# Each row is a phase. Units are 50M-token shares of the 7B + 3B proposal.
CURATED_MIX = (
    dict(fineweb_dedup=60, finemath4=25, cosmo2=24, stackv2_edu=16, wiki=11, procedural=4),
    dict(fineweb_dedup=12, finemath4=25, cosmo2=6, stackv2_edu=4, wiki=3, procedural=6, openmath2=4),
)


def quotas(weights, budget):
    """Largest remainder allocation, with stable tie breaking."""
    exact = {k: v * budget / sum(weights.values()) for k, v in weights.items()}
    targets = {k: int(v) for k, v in exact.items()}
    order = sorted(targets, key=lambda k: targets[k] - exact[k])
    for k in order[: budget - sum(targets.values())]:
        targets[k] += 1
    assert sum(targets.values()) == budget
    return targets


class Pool:
    def __init__(self, name, directory, seed):
        self.name = name
        src = directory / "pools" / name
        self.meta = json.loads((src / "manifest.json").read_text())
        self.tokens = np.memmap(src / "ids.u16", mode="r", dtype="<u2")
        self.ends = np.fromfile(src / "offsets.u64", dtype="<u8")
        self.hashes = np.fromfile(src / "hash.u64", dtype="<u8")
        assert self.meta["documents"] == len(self.hashes) == len(self.ends) - 1
        assert self.meta["tokens"] == self.ends[-1] == len(self.tokens)
        assert self.meta["sha256"] == digest(src / "ids.u16")
        self.order = list(range(len(self.hashes)))
        random.Random(f"{seed}:{self.name}").shuffle(self.order)
        self.collisions = 0
        self.extra = None

    def extend(self, extra):
        # Keep the order of the original pool unchanged until its documents run out.
        self.extra = extra
        self.meta = {
            "primary": self.meta,
            "extra": extra.meta,
            "tokens": self.meta["tokens"] + extra.meta["tokens"],
            "documents": self.meta["documents"] + extra.meta["documents"],
        }

    def next(self, seen):
        while self.order:
            row = self.order.pop()
            identity = int(self.hashes[row])
            if identity in seen:
                self.collisions += 1
                continue
            seen.add(identity)
            arr = self.tokens[int(self.ends[row]) : int(self.ends[row + 1])]
            if len(arr) < 2 or arr[-1] != EOS:
                raise ValueError(f"{self.name} has invalid document {row}")
            return arr
        if self.extra is not None:
            return self.extra.next(seen)
        raise ValueError(f"{self.name} exhausted. Add more data, never replay or drop a source.")


def pack(recipe, total=500_000_000, seed=1337, directory=DATA, *, schedule=None, source_dir=None):
    parts = [total * 7 // 10, total - total * 7 // 10]
    if schedule is None:
        if recipe not in ("curated", "quota", "baseline"):
            raise ValueError(f"unknown recipe {recipe}")
        mix = CURATED_MIX if recipe == "curated" else DOCUMENT_MIX
    else:
        if recipe in ("curated", "quota", "baseline", "curated-clean") or len(schedule) != len(parts):
            raise ValueError("custom schedules need a distinct name and two phases")
        if any(not w or min(w.values()) <= 0 for w in schedule):
            raise ValueError("expected strictly positive source weights")
        mix = schedule
    origin = directory if source_dir is None else source_dir
    document_mode = recipe == "baseline"
    sources = {name: Pool(name, origin, seed) for name in sorted(set().union(*mix))}
    if recipe == "quota":
        target = sum(quotas(w, t)["fineweb_edu"] for w, t in zip(mix, parts))
        if target > sources["fineweb_edu"].meta["tokens"]:
            sources["fineweb_edu"].extend(Pool("fineweb_extra", origin, seed))
    seen = set()
    dst = directory / f"{recipe}-{total}-{seed}"
    dst.mkdir(parents=True, exist_ok=True)
    temp = dst / "train.u16.partial"
    summary = []
    with temp.open("wb") as out:
        for phase, (weights, budget) in enumerate(zip(mix, parts), 1):
            rng = random.Random(seed + phase)
            names = sorted(weights)
            targets = quotas(weights, budget)
            used = Counter()
            counts = Counter()
            remaining = budget
            while remaining > 0:
                if document_mode:
                    probs = [weights[n] for n in names]
                else:
                    # Sample by remaining token quota adjusted for average document length.
                    probs = [
                        max(0, targets[n] - used[n])
                        * sources[n].meta["documents"]
                        / sources[n].meta["tokens"]
                        for n in names
                    ]
                name = rng.choices(names, weights=probs, k=1)[0]
                doc = sources[name].next(seen)
                count = min(len(doc), remaining if document_mode else targets[name] - used[name])
                out.write(doc[: count - 1].tobytes())
                out.write(EOS.to_bytes(2, "little"))
                remaining -= count
                used[name] += count
                counts[name] += 1
            if not document_mode:
                assert used == targets
            print(f"phase {phase} complete", dict(used), flush=True)
            summary.append(
                dict(tokens=budget, weights=weights, realized=dict(used), documents=dict(counts))
            )
        # A final shifted label is required. The last input is EOS and its target is ignored.
        out.write(EOS.to_bytes(2, "little"))
    assert temp.stat().st_size == (total + 1) * 2
    record = dict(
        recipe=recipe,
        seed=seed,
        total_tokens=total,
        eos=EOS,
        mode="document" if document_mode else "token",
        phases=summary,
        cross_source_duplicates={
            n: p.collisions + (p.extra.collisions if p.extra else 0) for n, p in sources.items()
        },
        pools={n: p.meta for n, p in sources.items()},
        sha256=digest(temp),
    )
    temp.replace(dst / "train.u16")
    (dst / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(recipe, total, record["sha256"], flush=True)
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", choices=["baseline", "quota", "curated"])
    ap.add_argument("--tokens", type=int, default=500_000_000)
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    pack(a.recipe, a.tokens, a.seed)
