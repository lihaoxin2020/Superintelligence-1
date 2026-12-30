"""Verify immutable receipts or rebuild the entire pilot from the pinned raw files in isolation."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from climb.fetch import ROOT, digest

PRINTS = json.loads(Path(__file__).with_name("fingerprints.json").read_text())


def check(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {actual}")


def verify(root, screen=False, extended=False):
    for name, sha in PRINTS["dev"].items():
        check(root / "corpus" / "dev" / name, sha)
    print("verified", len(PRINTS["dev"]), "validation streams", flush=True)
    targets = PRINTS["train"] | PRINTS["derived"]
    if screen:
        targets.update(PRINTS["screen"])
    for name, sha in targets.items():
        check(root / "corpus" / name / "train.u16", sha)
        print("verified", name, sha, flush=True)
    if extended:
        for name, sha in PRINTS["extended"].items():
            check(root / name, sha)
            print("verified", name, sha, flush=True)


def main(rebuild, workers, screen=False, extended=False):
    for name, sha in PRINTS["raw"].items():
        check(ROOT / "raw" / name, sha)
    print("verified", len(PRINTS["raw"]), "raw files", flush=True)
    if not rebuild:
        if extended:
            from climb.expand import supplement

            supplement()
        verify(ROOT, screen, extended)
        return
    with TemporaryDirectory(dir=ROOT, prefix="verify-build-") as temp:
        local = Path(temp)
        (local / "raw").symlink_to((ROOT / "raw").resolve(), target_is_directory=True)
        environment = dict(
            os.environ, SI_ROOT=str(local), CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false"
        )
        subprocess.run(
            [sys.executable, "-m", "climb.prepare", "--workers", str(workers)], env=environment, check=True
        )
        streams = list(PRINTS["train"])
        if screen:
            streams.extend(name for name in PRINTS["screen"] if not name.startswith("curated-clean-"))
        for name in streams:
            recipe, tokens, seed = name.rsplit("-", 2)
            subprocess.run(
                [sys.executable, "-m", "climb.mix", recipe, "--tokens", tokens, "--seed", seed],
                env=environment,
                check=True,
            )
        subprocess.run([sys.executable, "-m", "climb.clean_c"], env=environment, check=True)
        subprocess.run([sys.executable, "-m", "climb.order", "baseline"], env=environment, check=True)
        if screen:
            subprocess.run(
                [sys.executable, "-m", "climb.clean_c", "--tokens", "125000000"],
                env=environment,
                check=True,
            )
        if extended:
            for args in (
                ["climb.math_proxy"],
                ["climb.expand", "--workers", str(workers)],
                ["climb.long_mix", "--tokens", "2500000000"],
            ):
                subprocess.run([sys.executable, "-m", *args], env=environment, check=True)
        verify(local, screen, extended)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--extended", action="store_true", help="Include the held-out proxy and 2.5B stream")
    args = ap.parse_args()
    main(args.rebuild, args.workers, args.screen, args.extended)
