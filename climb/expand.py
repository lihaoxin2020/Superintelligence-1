"""Build separate, larger document pools from the existing public data snapshots."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path

from climb import prepare
from climb.audit import benchmark_prompts
from climb.fetch import ROOT, SOURCES, digest, fetch, raw_path
from climb.math_eval import gsm_rows
from climb.math_proxy import PROXY, items

OUTPUT = ROOT / "corpus" / "extended"
SHARDS = Path(__file__).with_name("extra_shards.json")
CAPS = {
    "fineweb_edu": 1080,
    "fineweb_dedup": 600,
    "finemath4": 510,
    "stackv2_edu": 259,
    "cosmo2": 254,
    "finemath": 204,
    "wiki": 119,
    "openwebmath": 107,
    "code_reasoning": 105,
    "pes2o": 74,
    "cosmopedia": 72,
    "arxiv": 68,
    "algebraic": 65,
    "stackexchange": 55,
    "nemotron_math": 51,
    "nemotron_code": 48,
    "procedural": 42,
    "nemotron_science": 36,
    "natural_reasoning": 24,
}


def supplement(fetch_missing=False):
    extra = json.loads(SHARDS.read_text())
    for key, spec in extra.items():
        src = SOURCES[key]
        if src["rev"] != spec["rev"] or src.get("max_mib") != spec.get("max_mib"):
            raise ValueError(f"changed raw source for {key}")
        for name, sha in spec["files"].items():
            if fetch_missing:
                fetch(key, name)
            if digest(raw_path(key) / name) != sha:
                raise ValueError(f"invalid new shard {name}")
            if name not in src["files"]:
                src["files"].append(name)


def guard_questions():
    for _, _, questions in benchmark_prompts():
        yield from questions
    for split in ("train", "dev"):
        for row in gsm_rows(split):
            yield row["question"]
    for q, _ in items():
        yield q


def strict_guard():
    guard = prepare.build_guard()
    # Include all original GSM training questions and both development sets
    # as a backstop against copied collections of exercises or worked solutions.
    for text in guard_questions():
        words = prepare.normalize(text).split()
        if len(words) < 13:
            if len(" ".join(words)) >= 24:
                guard.add_word(" " + " ".join(words) + " ", True)
        else:
            for offset in range(0, len(words) - 12, 7):
                guard.add_word(" " + " ".join(words[offset : offset + 13]) + " ", True)
            guard.add_word(" " + " ".join(words[-13:]) + " ", True)
    guard.make_automaton()
    return guard


def build(workers, names, download):
    if workers < 1 or any(k not in CAPS for k in names):
        raise ValueError("invalid worker count or source")
    supplement(download)
    prepare.DATA = OUTPUT
    prepare.GUARD_VERSION = ".".join(
        digest(p)
        for p in (
            Path(prepare.__file__),
            Path(__file__),
            SHARDS,
            Path(__file__).with_name("sources.json"),
            PROXY,
        )
    )
    prepare.GUARD = strict_guard()
    print("extended data guard", len(prepare.GUARD), flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        jobs = [pool.submit(prepare.build_pool, (k, CAPS[k])) for k in names or CAPS]
        for job in as_completed(jobs):
            job.result()
    for name in names or CAPS:
        folder = OUTPUT / "pools" / name
        r = json.loads((folder / "manifest.json").read_text())
        if digest(folder / "ids.u16") != r["sha256"]:
            raise ValueError(f"pool digest mismatch {name}")
        print("verified", name, r["tokens"], r["documents"], r["sha256"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    build(args.workers, args.names, args.fetch)
