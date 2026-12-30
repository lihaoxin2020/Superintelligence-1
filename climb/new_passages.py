"""Are whole new documents also new at the scale of a passage?"""

from pathlib import Path
import subprocess
import tempfile

import numpy as np

from climb.fetch import digest
from climb.matched_streams import DATA, EOS, OUTPUT, PARENT, RECIPES, TOTAL, SEED, SOURCES
from climb.repetition import boundaries, draw, wilson
from climb.runtime import write_json
from climb.spans import compile_scanner
from climb.verify import ensure, read

WIDTH = 64
SAMPLES = 131_072


def lookup(binary, path, samples, temp):
    """Return one hit flag per sample. Confirm each reported match outside the index."""
    query = temp / "passages.u16"
    output = temp / "positions.u64"
    ensure(
        samples.ndim == 2 and samples.dtype == np.dtype("<u2") and not (samples == EOS).any(), "bad samples"
    )
    samples.tofile(query)
    output.unlink(missing_ok=True)
    subprocess.run(
        [str(binary), "--lookup", str(query), str(path), str(samples.shape[1]), str(output)], check=True
    )
    first = np.fromfile(output, dtype="<u8")
    ensure(first.shape == (len(samples),), "short result")
    present = first != np.iinfo("uint64").max
    stream = np.memmap(path, dtype="<u2", mode="r")
    ensure(np.all(first[present] <= len(stream) - samples.shape[1]), "invalid index")
    pos = first.astype(np.int64)
    for sub in np.array_split(np.flatnonzero(present), 64):
        ensure(
            np.array_equal(samples[sub], stream[pos[sub, None] + np.arange(samples.shape[1])]),
            "inexact match",
        )
    return present


def sample():
    paths = [DATA / f"{k}-{TOTAL}-{SEED}" / "train.u16" for k in RECIPES]
    ref = DATA / PARENT / "train.u16"
    receipt = read(OUTPUT / "paired.json")
    ensure(
        digest(ref) == receipt["parent"] and receipt["layout"] == digest(OUTPUT / "layout.u64"),
        "reference changed",
    )
    rows = np.fromfile(OUTPUT / "layout.u64", dtype="<u8").reshape(-1, 4)
    ensure([digest(p) for p in paths] == [receipt["hashes"][k] for k in RECIPES], "sources changed")
    streams = [np.memmap(p, dtype="<u2", mode="r") for p in paths]
    edges = boundaries(streams[0])
    ensure(
        np.array_equal(edges, boundaries(streams[1])) and np.array_equal(np.diff(edges), rows[:, 1]),
        "pairing",
    )
    total, offset, doc = draw(edges, WIDTH, SAMPLES)
    sample_sources = rows[doc, 0]
    hits = []
    with tempfile.TemporaryDirectory(dir=OUTPUT) as scratch:
        tmp = Path(scratch)
        binary = tmp / "lookup"
        compile_scanner(binary)
        query = np.concatenate([v[offset[:, None] + np.arange(WIDTH)] for v in streams])
        hits = np.split(lookup(binary, ref, query, tmp), 2)
    ensure(np.all(hits[0]), "missing positive control")
    stats = []
    for key in ["all", *SOURCES]:
        include = np.ones(SAMPLES, dtype=bool) if key == "all" else sample_sources == SOURCES.index(key)
        count = int(include.sum())
        ensure(count > 0, "unsampled source")
        pos = int(hits[1][include].sum())
        low, high = wilson(pos / count, count)
        stats.append(
            dict(source=key, n=count, repeat=count, fresh=pos, share=pos / count, low=low, high=high)
        )
        print(key, count, pos, round(pos / count, 6), flush=True)
    write_json(
        OUTPUT / "passages.json",
        dict(width=WIDTH, eligible=total, source=digest(OUTPUT / "paired.json"), stats=stats),
    )


if __name__ == "__main__":
    sample()
