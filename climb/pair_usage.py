"""Measure training exposure to active input pairs, then stratify the B vs E text result."""

import argparse
import json
from pathlib import Path

import numpy as np

from climb.architecture import PAIR_SCHEME, SLOTS, pair_slots
from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.runtime import DEV, EOS, dev_data, dev_ids, write_json
from climb.sensitivity import BLOCK, values
from climb.verify import ensure, read

SEQ = 2048
OUT = ROOT / "audit" / "pair_usage"
BINS = ("no_history", "unseen", "1_to_9", "10_to_99", "100_to_999", "1000_plus")
LIMITS = (0, 1, 10, 100, 1000)
STREAM = "quota-500000000-1337"


def valid_pairs(x, seq=SEQ, eos=EOS):
    """Select active pairs within the same training context and document, excluding EOS labels.

    x contains ONLY input positions. A current input of EOS has no valid next-token
    label, and no later label can attend to it. A prediction *of* EOS still counts.
    """
    if seq < 1 or x.ndim != 1 or not len(x) or x.max() > eos:
        raise ValueError("invalid tokens")
    active = np.zeros(len(x), dtype=bool)
    active[1:] = (x[1:] != eos) & (x[:-1] != eos)
    active[::seq] = False
    i = np.flatnonzero(active)
    return i, x[i - 1].astype(np.int64) * eos + x[i]


def histogram(inputs, seq=SEQ, eos=EOS):
    if len(inputs) > np.iinfo(np.uint32).max:
        raise ValueError("uint32 counter limit exceeded")
    counts = np.zeros(eos * eos, dtype=np.uint32)
    active = 0
    chunk = seq * 1024
    for start in range(0, len(inputs), chunk):
        _, ids = valid_pairs(inputs[start : start + chunk], seq, eos)
        np.add.at(counts, ids, 1)
        active += len(ids)
    ensure(int(counts.sum(dtype=np.uint64)) == active, "pair count mismatch")
    return counts, active


def bin_indices(inputs, counts, seq=SEQ, eos=EOS):
    rows, keys = valid_pairs(inputs, seq, eos)
    group = np.zeros(len(inputs), dtype=np.int8)
    group[inputs == eos] = -1
    group[rows] = np.searchsorted(LIMITS, counts[keys], side="right")
    return group


def table_usage(counts, eos=EOS):
    active = np.flatnonzero(counts)
    carriers = []
    for start in range(0, len(active), 1 << 20):
        ids = active[start : start + (1 << 20)]
        a, b = pair_slots(ids // eos, ids % eos)
        carriers.append((a * SLOTS + b).astype(np.uint32))
    if not carriers:
        raise ValueError("no active pairs")
    joint = np.concatenate(carriers)
    usage = []
    for index in (joint // SLOTS, joint % SLOTS):
        diversity = np.bincount(index, minlength=SLOTS)
        traffic = np.bincount(index, weights=counts[active], minlength=SLOTS)
        usage.append(
            dict(
                used_rows=int((diversity > 0).sum()),
                median_distinct_pairs=float(np.median(diversity)),
                maximum_distinct_pairs=int(diversity.max()),
                largest_one_pct_share=float(np.sort(traffic)[-round(SLOTS * 0.01) :].sum() / traffic.sum()),
                positions=int(traffic.sum()),
            )
        )
    joint.sort()
    unique = 1 + int(np.count_nonzero(joint[1:] != joint[:-1]))
    return dict(unique_pairs=len(active), unique_row_combinations=unique, tables=usage)


def prepare():
    source = ROOT / "corpus" / STREAM / "train.u16"
    expected = read(Path(__file__).with_name("fingerprints.json"))["train"][STREAM]
    ensure(digest(source) == expected, "unexpected pretraining stream")
    x = np.memmap(source, mode="r", dtype="<u2")[:-1]
    ensure(len(x) == 500_000_000, "wrong budget")
    counts, n = histogram(x)
    print("eligible", n, flush=True)
    tables = table_usage(counts)
    ensure(tables["unique_pairs"] == tables["unique_row_combinations"], "shared row pair")
    ensure(all(v["used_rows"] == SLOTS and v["positions"] == n for v in tables["tables"]), "table usage")
    print(tables, flush=True)
    groups = {k: bin_indices(buf[:-1], counts) for k, buf in dev_data().items()}
    OUT.mkdir(exist_ok=True, parents=True)
    dest = OUT / "groups.npz"
    np.savez_compressed(dest, **groups)
    bins = {k: {b: int((g == i).sum()) for i, b in enumerate(BINS)} for k, g in groups.items()}
    report = dict(
        stream=STREAM,
        scheme=PAIR_SCHEME,
        sha256=expected,
        holdouts=dev_ids(),
        groups_sha256=digest(dest),
        active=n,
        no_history=int((x != EOS).sum()) - n,
        ignored=int((x == EOS).sum()),
        **tables,
        development=bins,
    )
    print(json.dumps(bins))
    write_json(OUT / "usage.json", report)
    return report


def stratify(reference, candidate, bins, seed=723, reps=10000, block=BLOCK):
    rng = np.random.default_rng(seed)
    output = {}
    for k, group in bins.items():
        a, b = reference[k], candidate[k]
        ensure(a.shape == b.shape == group.shape and len(group) % block == 0, "label alignment")
        active = group >= 0
        ensure(np.isin(group, [-1, *range(len(BINS))]).all(), "unexpected bin")
        ensure((a[~active] == 0).all() and (b[~active] == 0).all(), "nonzero ignored cost")
        size = len(group) // block
        draws = rng.multinomial(size, np.full(size, 1 / size), size=reps)
        output[k] = {}
        for i, name in enumerate(BINS):
            keep = group == i
            n = int(keep.sum())
            if not n:
                continue
            weight = keep.reshape(-1, block).sum(1)
            totals = ((b.astype(np.float64) - a) * keep).reshape(-1, block).sum(1)
            denominator = draws @ weight
            valid = denominator > 0
            boot = (draws[valid] @ totals) / denominator[valid]
            left, right = [float(np.mean(x[keep], dtype=np.float64)) for x in (a, b)]
            low, high = np.quantile(boot, [0.025, 0.975])
            output[k][name] = dict(
                reference=left,
                candidate=right,
                delta=right - left,
                low=float(low),
                high=float(high),
                labels=n,
                draws=len(boot),
            )
        ensure(sum(g["labels"] for g in output[k].values()) == int(active.sum()), "label total")
    return output


def exposure_files():
    setup = read(OUT / "usage.json")
    dest = OUT / "groups.npz"
    ensure(
        setup["holdouts"] == dev_ids() and digest(dest) == setup["groups_sha256"], "invalid bin provenance"
    )
    ensure(setup.get("scheme") == PAIR_SCHEME, "incompatible pair scheme")
    with np.load(dest, allow_pickle=False) as f:
        bins = {k: f[k] for k in DEV}
    for k, groups in bins.items():
        ensure(
            {b: int((groups == i).sum()) for i, b in enumerate(BINS)} == setup["development"][k],
            "bin membership counts changed",
        )
    return setup, bins


def check_totals(summary, split):
    """The group losses should recover the unconditioned estimate per domain."""
    ensure(set(split) == set(summary) - {"mean"}, "domain mismatch")
    for domain, groups in split.items():
        overall = summary[domain]
        n = sum(v["labels"] for v in groups.values())
        ensure(n == overall["labels"] and n > 0, "exposure label count")
        for key in ("reference", "candidate", "delta"):
            combined = sum(v[key] * v["labels"] for v in groups.values()) / n
            ensure(abs(combined - overall[key]) < 1e-7, "exposure result mismatch")


def evaluate(ref, candidate):
    setup, bins = exposure_files()
    for name, lookup in [(ref, False), (candidate, True)]:
        cfg = read(run_dir(name) / "run.json")["config"]
        if lookup:
            ensure(setup["scheme"] == cfg.get("bigram_scheme") == PAIR_SCHEME, "incompatible pair scheme")
        ensure(
            cfg["data_hash"] == setup["sha256"] and bool(cfg.get("bigram")) == lookup, "incompatible run"
        )
    results = stratify(values(ref), values(candidate), bins)
    write_json(
        OUT / f"{candidate}-vs-{ref}.json",
        dict(
            reference=ref,
            candidate=candidate,
            results=results,
            groups_sha256=setup["groups_sha256"],
            seed=723,
            replicates=10000,
        ),
    )
    for key, data in results.items():
        print(key, {g: round(r["delta"], 5) for g, r in data.items()})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compare", nargs=2, metavar=("BASE", "BIGRAM"))
    args = p.parse_args()
    if args.compare:
        evaluate(*args.compare)
    else:
        prepare()
