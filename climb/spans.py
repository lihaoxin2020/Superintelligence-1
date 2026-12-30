"""Sensitivity check for exact token spans shared across pretraining and validation."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from climb.fetch import ROOT, digest
from climb.runtime import DEV, EOS, dev_data, dev_ids, write_json

PILOTS = ("baseline-500000000-1337", "quota-500000000-1337", "curated-clean-500000000-1337")
AUDIT = ROOT / "audit" / "spans"


def compile_scanner(binary):
    src = Path(__file__).with_suffix(".cpp")
    subprocess.run(
        ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", str(src), "-o", str(binary)], check=True
    )


def scan(binary, ref, stream, width, mask):
    subprocess.run([str(binary), str(ref), str(stream), str(width), str(mask)], check=True)
    result = np.fromfile(mask, dtype="u1")
    if 2 * len(result) != ref.stat().st_size or result.max() > 1:
        raise ValueError("malformed coverage mask")
    return result.astype(bool)


def summarize(samples, masks):
    out = {}
    for key in DEV:
        valid = samples[key][:-1] != EOS
        total = int(valid.sum())
        marked = int(np.count_nonzero(valid & masks[key][1:]))
        out[key] = dict(labels=total, covered=marked, fraction=marked / total)
    return out


def prepare(widths, streams):
    AUDIT.mkdir(parents=True, exist_ok=True)
    samples = dev_data()
    with tempfile.TemporaryDirectory(dir=AUDIT) as scratch:
        folder = Path(scratch)
        binary = folder / "spans"
        compile_scanner(binary)
        dev = folder / "held.u16"
        # An additional EOS here prevents a match crossing two validation sources.
        np.concatenate([np.append(samples[k], np.uint16(EOS)) for k in DEV]).astype("<u2").tofile(dev)
        for name in streams:
            if Path(name).name != name or name in ("..", ".", ""):
                raise ValueError("invalid stream name")
            corpus = ROOT / "corpus" / name
            source = corpus / "train.u16"
            receipt = json.loads((corpus / "manifest.json").read_text())
            sha = digest(source)
            if receipt["sha256"] != sha or receipt["eos"] != EOS:
                raise ValueError("training stream mismatch")
            for width in widths:
                out = AUDIT / f"{name}-w{width}"
                out.mkdir(exist_ok=True)
                full = scan(binary, dev, source, width, folder / "mask")
                masks = {}
                start = 0
                for key in DEV:
                    end = start + len(samples[key])
                    masks[key] = full[start:end]
                    if full[end] or np.any(masks[key] & (samples[key] == EOS)):
                        raise ValueError("span crossed a document boundary")
                    start = end + 1
                stats = summarize(samples, masks)
                target = out / "mask.npz"
                np.savez_compressed(target, **masks)
                write_json(
                    out / "coverage.json",
                    dict(
                        width=width,
                        stream=name,
                        data=sha,
                        holdouts=dev_ids(),
                        mask=digest(target),
                        domains=stats,
                    ),
                )
                print(width, name, {k: round(100 * v["fraction"], 4) for k, v in stats.items()}, flush=True)


def union(width=32, streams=PILOTS):
    samples = dev_data()
    masks = {k: np.zeros_like(samples[k], dtype=bool) for k in DEV}
    fingerprints = {}
    for name in streams:
        directory = AUDIT / f"{name}-w{width}"
        path = directory / "mask.npz"
        meta = json.loads((directory / "coverage.json").read_text())
        if meta["holdouts"] != dev_ids() or digest(path) != meta["mask"] or meta["width"] != width:
            raise ValueError("incompatible or invalid masks")
        fingerprints[name] = meta["data"]
        with np.load(path, allow_pickle=False) as f:
            for k in DEV:
                masks[k] |= f[k]
    return masks, dict(
        streams=fingerprints, width=width, holdouts=dev_ids(), domains=summarize(samples, masks)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--streams", nargs="+", default=PILOTS)
    ap.add_argument("--widths", nargs="+", type=int, default=[32])
    args = ap.parse_args()
    prepare(args.widths, args.streams)
    for width in args.widths:
        _, receipt = union(width, args.streams)
        print(width, "union", {k: round(100 * v["fraction"], 4) for k, v in receipt["domains"].items()})
