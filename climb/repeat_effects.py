"""Reconcile both single-seed comparisons against each paired 500M study."""

from math import expm1, isclose

SEEDS = (1337, 7331)
MODELS = {
    "a": ("a01-si1-73m-500m", "a02-si1-73m-500m"),
    "b": ("b01-token-73m-500m", "b02-token-73m-500m"),
    "c": ("c01-curated-73m-500m", "c02-curated-73m-500m"),
    "rates": ("g08-rates-73m-500m", "g11-rates-73m-500m"),
    "routed": ("g09-routed-73m-500m", "g12-routed-73m-500m"),
    "extended": ("k01-mix-73m-500m", "k02-mix-73m-500m"),
    "fullkv": ("n01-fullkv-73m-500m", "n02-fullkv-73m-500m"),
    "cool": ("p01-cool-73m-500m", "p02-cool-73m-500m"),
}
STUDIES = {
    ("a", "b"): "Token quotas",
    ("b", "c"): "More math in the mix",
    ("a", "c"): "Quotas and more math",
    ("b", "rates"): "Tune optimizer rates",
    ("rates", "routed"): "Add five-block AttnRes",
    ("routed", "extended"): "Switch to 19 sources",
    ("a", "extended"): "All changes from A to K",
    ("extended", "fullkv"): "Trade MLP width for KV heads",
    ("extended", "cool"): "Cool down for the last 30%",
}


def _index(items):
    result = {}
    for k, value in items:
        if k in result:
            raise ValueError(f"duplicate seed study record {k}")
        result[k] = value
    return result


def _reduction(d):
    return -100 * expm1(d)


def summarize(effects, studies, ledger):
    """Display the same seeds in each column, with unfiltered results only."""
    jobs = _index((r["name"], r) for r in ledger)
    included = {n for group in MODELS.values() for n in group}
    singles = _index(
        (
            (r["reference"].removesuffix("-dev"), r["candidate"].removesuffix("-dev"), r["metric"]),
            r["delta"],
        )
        for r in effects
        if (r["measure"], r["metric"]) in {("dev", "science"), ("text", "mean")}
        and not (r["clean"] or r.get("filter") or r.get("streams"))
        and r["reference"].removesuffix("-dev") in included
        and r["candidate"].removesuffix("-dev") in included
    )
    estimates = _index(
        ((r["reference_arm"], r["candidate_arm"], r["metric"]), r)
        for r in studies
        if r["metric"] in ("science", "mean")
    )
    rows = []
    for (a, b), change in STUDIES.items():
        if not any((a, b, key) in estimates for key in ("science", "mean")):
            continue
        row = dict(change=change, reference_arm=a, candidate_arm=b)
        for i, prefix in enumerate(("first", "second")):
            x, y = MODELS[a][i], MODELS[b][i]
            for n in (x, y):
                job = jobs.get(n, {})
                if (job.get("seed"), job.get("method"), job.get("tokens"), job.get("status")) != (
                    SEEDS[i],
                    "pretrain",
                    500_000_000,
                    "matched",
                ):
                    raise ValueError(f"unexpected pretraining record for {n}")
            if (x, y, "mean") not in singles or (x, y, "science") not in singles:
                raise ValueError(f"missing individual metrics for {x} and {y}")
            row.update(
                {
                    prefix + "_seed": SEEDS[i],
                    prefix + "_reference": x,
                    prefix + "_candidate": y,
                    prefix + "_ppl_drop_pct": _reduction(singles[x, y, "mean"]),
                    prefix + "_science_pp": 100 * singles[x, y, "science"],
                }
            )
        for metric in ("mean", "science"):
            pooled = estimates.get((a, b, metric))
            if not pooled or pooled["resamples"] != 10000:
                raise ValueError(f"incomplete study of {a} and {b}")
            pair = [singles[x, y, metric] for x, y in zip(MODELS[a], MODELS[b], strict=True)]
            for k, v in (("delta", sum(pair) / 2), ("first_seed", pair[0]), ("second_seed", pair[1])):
                if not isclose(pooled.get(k, v), v, abs_tol=1e-9):
                    raise ValueError(f"mismatched {metric} {k} for {a} and {b}")
            if metric == "mean":
                # Average log loss first and reverse the bounds when converting to a reduction.
                row.update(
                    ppl_drop_pct=_reduction(pooled["delta"]),
                    ppl_low=_reduction(pooled["high"]),
                    ppl_high=_reduction(pooled["low"]),
                )
            else:
                row.update(
                    science_pp=100 * pooled["delta"],
                    science_low=100 * pooled["low"],
                    science_high=100 * pooled["high"],
                )
        rows.append(row)
    return rows
