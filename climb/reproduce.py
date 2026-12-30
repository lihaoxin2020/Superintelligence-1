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
    actual = digest(path, release=True)
    if actual != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {actual}")


def check_scale(short, long):
    """Require the same 19 pools, with each phase scaled by exactly five."""
    if len(short["pools"]) != 19 or short["pools"] != long["pools"]:
        raise ValueError("different data pools")
    for data, total in ((short, 500_000_000), (long, 2_500_000_000)):
        if data["recipe"] != "extended" or data["seed"] != 1337 or data["total_tokens"] != total:
            raise ValueError("unexpected extended stream")
        first = 7 * total // 10
        for phase, count in zip(data["phases"], (first, total - first), strict=True):
            if phase["tokens"] != count or sum(phase["realized"].values()) != count:
                raise ValueError("incorrect phase totals")
    for a, b in zip(short["phases"], long["phases"], strict=True):
        if {key: 5 * count for key, count in a["realized"].items()} != b["realized"]:
            raise ValueError("source quotas changed within a phase")


def verify(root, screen=False, extended=False, matched=False):
    for name, sha in PRINTS["dev"].items():
        check(root / "corpus" / "dev" / name, sha)
    print("verified", len(PRINTS["dev"]), "validation streams", flush=True)
    targets = PRINTS["train"] | PRINTS["derived"]
    if screen:
        targets.update(PRINTS["screen"])
    for name, sha in targets.items():
        check(root / "corpus" / name / "train.u16", sha)
        print("verified", name, sha, flush=True)
    if extended or matched:
        fixed = PRINTS["extended"] | (PRINTS["matched"] if matched else {})
        for name, sha in fixed.items():
            check(root / name, sha)
            print("verified", name, sha, flush=True)

    if matched:

        def manifest(n):
            folder = root / "corpus" / f"extended-{n}-1337"
            return json.loads((folder / "manifest.json").read_text())

        check_scale(manifest(500_000_000), manifest(2_500_000_000))
        print("verified identical pools and fivefold phase quotas")


def main(rebuild, workers, screen=False, extended=False, matched=False):
    extended = extended or matched
    for name, sha in PRINTS["raw"].items():
        check(ROOT / "raw" / name, sha)
    print("verified", len(PRINTS["raw"]), "raw files", flush=True)
    if not rebuild:
        if extended:
            from climb.expand import supplement

            supplement()
        verify(ROOT, screen, extended, matched)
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
            commands = [
                ["climb.math_proxy"],
                ["climb.expand", "--workers", str(workers)],
                ["climb.long_mix", "--tokens", "2500000000"],
            ]
            if matched:
                commands.append(["climb.long_mix", "--tokens", "500000000"])
            for args in commands:
                subprocess.run([sys.executable, "-m", *args], env=environment, check=True)
        verify(local, screen, extended, matched)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--extended", action="store_true", help="Include the held-out proxy and 2.5B stream")
    ap.add_argument(
        "--matched", action="store_true", help="Verify both extended budgets and their phase quotas"
    )
    args = ap.parse_args()
    main(args.rebuild, args.workers, args.screen, args.extended, args.matched)
