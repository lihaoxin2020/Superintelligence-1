"""Compare extra decimal and integer examples matched by number of operations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from climb.decimals import extract as decimal_trace
from climb.practice import DATA, candidates, raw
from climb.verify import ensure


DECIMAL = DATA / "decimal-scans"


def files():
    paths = raw() + raw(extra=True)
    ensure(len(paths) == len(set(p.name for p in paths)) == 17, "TinyGSM sources")
    return paths


def scan(workers):
    paths = files()
    DECIMAL.mkdir(exist_ok=True, parents=True)
    ensure(1 <= workers <= len(paths), "number of workers")
    check = partial(candidates, extractor=decimal_trace, directory=DECIMAL)
    with ProcessPoolExecutor(workers) as executor:
        results = list(executor.map(check, paths))
    print(
        "evaluated",
        sum(r["rows"] for r in results),
        "accepted",
        sum(sum(r["eligible"].values()) for r in results),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("scan",))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.action == "scan":
        scan(args.workers)
