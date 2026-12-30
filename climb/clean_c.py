"""Replace a single known contaminated FineMath document before training C.

Keep other examples, positions, source totals, phase boundary and valid label count
unchanged. Retain the original stream as a reproducible parent, never fit on it.
"""
import argparse
import hashlib
import json
import mmap
import shutil
from pathlib import Path

import numpy as np

from climb.audit import exact_hits, index_prompts
from climb.fetch import digest
from climb.math_eval import gsm_rows
from climb.mix import DATA, EOS, Pool
from climb.prepare import tokenizer
from climb.runtime import write_json

ROW = 2198
SEED = 1337


def replace_one(path, start, before, after):
    if before[-1] != EOS or not (len(before) <= len(after) and after[-1] == EOS):
        raise ValueError("invalid document lengths")
    if (before[:-1] == EOS).any() or (after[:-1] == EOS).any():
        raise ValueError("document contains an internal EOS")
    with path.open("r+b") as f:
        if start:
            f.seek((start - 1) * 2)
            if f.read(2) != EOS.to_bytes(2, "little"):
                raise ValueError("replacement would split a document")
        if f.read(before.nbytes) != before.tobytes():
            raise ValueError("unexpected parent data")
        f.seek(start * 2)
        f.write(after[: len(before) - 1].tobytes())
        f.write(EOS.to_bytes(2, "little"))


def build(tokens=500_000_000):
    name = f"curated-{tokens}-{SEED}"
    parent = DATA / name
    train = parent / "train.u16"
    meta = json.loads((parent / "manifest.json").read_text())
    hashes = json.loads(Path(__file__).with_name("fingerprints.json").read_text())
    expected = (hashes["train"] | hashes["screen"])[name]
    if digest(train) != expected or meta["sha256"] != expected:
        raise ValueError("unexpected parent stream")
    pool = Pool("finemath4", DATA, SEED)
    if pool.meta["sha256"] != meta["pools"]["finemath4"]["sha256"]:
        raise ValueError("wrong source pool")

    def document(i):
        return pool.tokens[int(pool.ends[i]) : int(pool.ends[i + 1])]

    before = document(ROW)
    tok = tokenizer()
    dev = [
        np.array(tok.encode(x["question"].strip(), add_special_tokens=False).ids, dtype="<u2").tobytes()
        for x in gsm_rows("dev")
    ]
    excluded = [i for i, seq in enumerate(dev) if seq in before.tobytes()]
    if excluded != [0, 199, 228, 279] or len(before) != 32616:
        raise ValueError("unexpected development overlap")
    official = index_prompts(tok)
    with train.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as packed:
        pos = packed.find(before.tobytes())
        if pos < 0 or pos % 2 or packed.find(before.tobytes(), pos + 2) >= 0:
            raise ValueError("expected one copy of the target document")
        # Deterministic order, minimal amount truncated. Require an unused prefix in the
        # original packed stream and no exact prompts from our benchmark set.
        lengths = np.diff(pool.ends)
        for i in np.argsort(lengths, kind="stable"):
            if lengths[i] < len(before):
                continue
            candidate = document(i)
            if packed.find(candidate[:64].tobytes()) >= 0:
                continue
            if any(q in candidate.tobytes() for q in dev) or exact_hits(candidate, *official):
                continue
            break
        else:
            raise ValueError("no eligible replacement")
    out = DATA / f"curated-clean-{tokens}-{SEED}"
    out.mkdir(exist_ok=True)
    temp = out / "train.u16.partial"
    shutil.copyfile(train, temp)
    replace_one(temp, pos // 2, before, candidate)
    a, b = [np.memmap(p, dtype="<u2", mode="r") for p in (train, temp)]
    start = pos // 2
    stop = start + len(before)
    if not (
        np.array_equal(a[:start], b[:start])
        and np.array_equal(a[stop:], b[stop:])
        and np.array_equal(a[start:stop] == EOS, b[start:stop] == EOS)
    ):
        raise ValueError("unexpected differences")
    sha = digest(temp)
    record = dict(
        meta,
        recipe="curated-clean",
        sha256=sha,
        parent_sha256=expected,
        replacement=dict(
            source="finemath4",
            old_row=ROW,
            new_row=int(i),
            start=start,
            stop=stop,
            original_size=len(before),
            new_size=len(candidate),
            gsm_dev=excluded,
            before=hashlib.sha256(before.tobytes()).hexdigest(),
            after=hashlib.sha256(b[start:stop].tobytes()).hexdigest(),
        ),
    )
    dest = out / "train.u16"
    if dest.exists() and digest(dest) != sha:
        raise ValueError("refusing to replace a different derived corpus")
    temp.replace(dest)
    write_json(out / "manifest.json", record)
    print("curated-clean", sha, record["replacement"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=500_000_000, choices=[125_000_000, 500_000_000])
    build(parser.parse_args().tokens)
