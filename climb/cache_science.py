"""Pre-encode the local ranking pools once. Offline verification still retokenizes from raw inputs."""

import argparse
import hashlib
import json
from pathlib import Path

from climb.adapt_data import Question, get_sources
from climb.choices import SCIENCE, corpus_file
from climb.fetch import ROOT, digest, paths, raw_path
from climb.prepare import protected

DEFAULT = "arc_easy,arc_challenge,sciq,obqa,qasc"


def destination(names):
    # Order is part of cross-pool deduplication. Repetition counts are applied later.
    h = hashlib.sha256()
    for x in (
        "adapt_data.py",
        "choices.py",
        "prepare.py",
        "instruction.py",
        "cache_science.py",
        "sources.json",
    ):
        h.update(digest(Path(__file__).with_name(x)).encode())
    h.update(digest(raw_path("released") / "tokenizer.json").encode())
    for task in names:
        h.update(task.encode())
        file = corpus_file(task, "train") if task in SCIENCE else paths(task)[0]
        h.update(digest(file).encode())
    for text in protected():
        h.update(text.encode())
        h.update(b"\x00")
    return ROOT / "encoded_science" / (h.hexdigest() + ".json")


class Cached:
    def __init__(self, meta, examples):
        self.meta = meta
        self.data, self.lengths, self.widths = [], [], []
        signature = hashlib.sha256()
        for pairs, label, chars in examples:
            q = Question([(x, n) for x, n in pairs], label, chars)
            signature.update(repr(q).encode())
            self.data.append(q)
            self.lengths.append(max(len(x) - 1 for x, _ in pairs))
            self.widths.append(len(pairs))
        if not self.data or len(self.data) != meta["records"] or signature.hexdigest() != meta["sha256"]:
            raise ValueError("invalid science tokens or metadata")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


def read(names):
    target = destination(names)
    if not target.exists():
        return None
    raw = json.loads(target.read_bytes())
    if list(raw) != list(names) or any(raw[k]["meta"]["source"] != k for k in names):
        raise ValueError("different source order in science cache")
    return {k: Cached(**raw[k]) for k in names}


def create(spec):
    original, reps = get_sources("science", spec)
    target = destination(reps)
    records = {
        k: dict(meta=data.meta, examples=[[q.pairs, q.label, q.chars] for q in data])
        for k, data in original.items()
    }
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".partial")
    with temp.open("w") as f:
        json.dump(records, f, separators=(",", ":"))
    temp.replace(target)
    result = read(reps)
    for k, source in original.items():
        other = result[k]
        if (source.data, source.lengths, source.widths) != (other.data, other.lengths, other.widths):
            raise ValueError(f"science round-trip mismatch in {k}")
        print(k, len(other), other.meta["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", default=DEFAULT)
    create(parser.parse_args().pools)
