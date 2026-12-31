"""Summarize the frozen test slate. Refuse incomplete, changed or unaudited measurements."""

import math

import numpy as np

from climb import selection
from climb.choices import HEADLINE, SCIENCE, TEST, split_for
from climb.fetch import ROOT, digest
from climb.ledger import completed
from climb.paired import compare_items
from climb.runtime import write_json
from climb.shortlist import text_loss
from climb.verify import ensure, read

PRIMARY = ("scratch", "derivative")
REFERENCE = "reference"
REPS = 100_000
SEED = 17431
TASKS = dict(choices=TEST, math=("gsm8k", "math500"))
SUFFIX = dict(choices="-test", math="-math-test")
METRICS = {
    **HEADLINE,
    "hellaswag": "acc_norm",
    "piqa": "acc",
    "winogrande": "acc",
    "gsm8k": "correct",
    "math500": "correct",
}


def common(roles):
    for k in (REFERENCE, *PRIMARY):
        ensure(roles["choices"][k] == roles["math"][k], "headline models must use the same weights")
    ensure(roles["choices"][REFERENCE] == "released", "wrong release")
    ensure(len({roles["choices"][k] for k in (REFERENCE, *PRIMARY)}) == 3, "duplicate primary models")
    by_name = {}
    for suite, names in roles.items():
        for tag, name in names.items():
            row = by_name.setdefault(name, dict(roles=[], suites=[]))
            if tag not in row["roles"]:
                row["roles"].append(tag)
            if suite not in row["suites"]:
                row["suites"].append(suite)
    return by_name


def budgets(name, models, jobs):
    """Count a shared pretraining ancestor once even when the branches have different depths."""
    stack = [name]
    seen = set()
    prior = pretrain = 0
    public = False
    extra = dict(input_positions=0, training_labels=0, replay_positions=0, generated_actions=0)
    elapsed = 0.0
    while stack:
        child = stack.pop()
        if child in seen:
            continue
        seen.add(child)
        model = models[child]
        kind = model["kind"]
        if kind == "release":
            public = True
            prior = 20_000_000_000
            continue
        if kind == "blend":
            stack.extend(model["components"])
            stack.append(model["parent"])
            continue
        r = jobs[child]
        ensure(r["status"] == "matched" and model["sha256"] == r["checkpoint"], "unchecked training cost")
        elapsed += r["active_s"]
        if kind == "pretrain":
            ensure(model["tokens"] == r["tokens"], "incorrect pretraining cost")
            pretrain += r["tokens"]
        else:
            stack.append(model["parent"])
            ensure(model["positions"] == r["tokens"], "incorrect stage cost")
            if kind == "continuation":
                pretrain += r["tokens"]
            else:
                extra["input_positions"] += r["tokens"]
                extra["training_labels"] += r["labels"]
                extra["replay_positions"] += r["replay"]
                extra["generated_actions"] += r["generated"]
    ensure(public != bool(pretrain), "ambiguous base")
    return dict(public_parent=public, pretraining=prior + pretrain, local_active_s=elapsed, **extra)


def wide_interval(pairs, rng, reps=REPS):
    """Bootstrap the same paired answers within each task. A row is one stratum."""
    ensure(len(pairs) > 0 and reps > 0, "empty bootstrap")
    sample = np.zeros(reps, dtype=np.float64)
    mean = 0.0
    for r in pairs:
        n, nwins, nloss = r["n"], r["wins"], r["losses"]
        ensure(n > 0 and min(nwins, nloss) >= 0 and nwins + nloss <= n, "invalid pair counts")
        # Sampling an item with replacement is equivalent to sampling its paired result.
        win, loss, _ = rng.multinomial(n, [nwins / n, nloss / n, (n - nloss - nwins) / n], size=reps).T
        sample += (win - loss) / n
        mean += (nwins - nloss) / n
    tail = 0.05 / (len(PRIMARY) * 2) / 2
    lo, hi = np.quantile(sample / len(pairs), [tail, 1 - tail])
    return dict(
        wide_level=1 - 2 * tail, wide_low=float(lo), wide_high=float(hi), check_delta=mean / len(pairs)
    )


def endpoints(reference, name, suite, primary, rng):
    """Always use complete unfiltered scores here. Overlap checks are separate."""
    left = reference + SUFFIX[suite]
    right = name + SUFFIX[suite]
    values = compare_items(left, right, TASKS[suite], 417, 10_000)
    result = []
    for task in TASKS[suite]:
        key = task + "/" + METRICS[task]
        v = values[key]
        n = v["n"]
        right_count = round(n * v["candidate"])
        left_count = round(n * v["reference"])
        ensure(right_count - left_count == v["wins"] - v["losses"], "count mismatch")
        if task in ("gsm8k", "math500"):
            ensure(n == (1319 if task == "gsm8k" else 500), "incomplete math test")
        result.append(
            dict(task=task, scoring=METRICS[task], correct=right_count, reference_correct=left_count, **v)
        )
    if suite == "choices":
        result.append(dict(task="science", scoring="mean", **values["science"]))
    if primary:
        part = [r for r in result if r["task"] in (SCIENCE if suite == "choices" else ("gsm8k",))]
        target = next(x for x in result if x["task"] == ("science" if suite == "choices" else "gsm8k"))
        wide = wide_interval(part, rng)
        ensure(abs(wide.pop("check_delta") - target["delta"]) < 1e-12, "inconsistent bootstrap")
        target.update(wide)
    return result


def compile_results(record, jobs):
    roles = record["roles"]
    groups = common(roles)
    models = record["models"]
    ref = roles["choices"][REFERENCE]
    leaders = [roles["choices"][k] for k in PRIMARY]
    ensure(all(models[k]["kind"] == "blend" for k in leaders), "expected one combined model for both tests")
    result = []
    summary = []
    # Generate the primary draws in fixed model and task order independent of diagnostic roles.
    rng = np.random.default_rng(SEED)
    for name in [ref, *leaders, *sorted(set(groups) - {ref, *leaders})]:
        role = groups[name]
        label = (
            PRIMARY[leaders.index(name)]
            if name in leaders
            else (REFERENCE if name == ref else ", ".join(role["roles"]))
        )
        model = models[name]
        cost = budgets(name, models, jobs)
        if name in leaders:
            ensure(cost["public_parent"] == (label == "derivative"), "wrong model family")
        loss = text_loss(name, model["sha256"])
        row = dict(
            name=name, role=label, parameters=model["params"], weights=model["sha256"], text=loss, **cost
        )
        for suite in TASKS:
            if suite not in role["suites"]:
                continue
            entries = endpoints(ref, name, suite, name in leaders, rng)
            for metric in entries:
                result.append(dict(name=name, role=label, **metric))
                row[metric["task"]] = metric["candidate"]
        summary.append(row)
    return summary, result


EXTRA = ("extended-2500000000-1337", "repeat-500000000-1337", "fresh-500000000-1337")


def common_omissions(record):
    """Use one fixed set of question indices for both sides of each comparison."""
    from climb.near_math import RECEIPT as arithmetic, check_training_sets
    from climb.near_science import RECEIPT as science
    from climb.paired import exclusions
    from climb.checkpoint import run_dir

    sc = read(science)
    ma = read(arithmetic)
    for name, node in record["models"].items():
        if node["kind"] == "science":
            cfg = read(run_dir(name) / "run.json")["config"]
            ensure(cfg["datasets"] == sc["pools"], "different science supervision")
    settings = record["settings"]["choices"]
    files = settings["files"]
    omit = exclusions(TEST, EXTRA)
    for k in SCIENCE:
        row = sc["splits"]["test"][k]
        ensure(row["file"] == files[k] and settings["splits"][k] == "test", "different science tests")
        omit.setdefault((k, "test"), set()).update(row["excluded"])
    for k, n in [("gsm8k", 1319), ("math500", 500)]:
        ensure(ma["totals"][k] == n, "different math test counts")
        omit.setdefault((k, "test"), set()).update(ma["excluded"][k])
    receipts = check_training_sets(ROOT, record["models"])
    return omit, dict(science=digest(science), math=digest(arithmetic), **receipts)


def attach_sensitivity(tests, omit, *, roles=PRIMARY, reference="released", adjusted=True):
    """Secondary estimates on common retained questions. Keep every primary field intact."""
    rng = np.random.default_rng(SEED)
    for role in roles:
        group = {r["task"]: r for r in tests if r["role"] == role}
        ensure(len(group) == 1 + sum(map(len, TASKS.values())), "incomplete primary comparison")
        for suite, tasks in TASKS.items():
            suffix = SUFFIX[suite]
            name = group[tasks[0]]["name"]
            values = compare_items(reference + suffix, name + suffix, tasks, 417, 10000, omit=omit)
            target = "science" if suite == "choices" else "gsm8k"
            components = SCIENCE if suite == "choices" else ("gsm8k",)
            for task in tasks:
                row = group[task]
                scores = values[task + "/" + METRICS[task]]
                split = split_for(task, "test") if suite == "choices" else "test"
                removed = len(omit.get((task, split), ()))
                ensure(row["name"] == name and scores["n"] + removed == row["n"], "filtered counts differ")
                row.update({f"filtered_{k}": v for k, v in scores.items()})
                row["excluded"] = removed
            if target == "science":
                score = group["science"]
                score.update({"filtered_" + k: v for k, v in values["science"].items()})
                score["excluded"] = sum(group[t]["excluded"] for t in components)
                score["filtered_n"] = sum(group[t]["filtered_n"] for t in components)
            if not adjusted:
                continue
            interval = wide_interval([values[t + "/" + METRICS[t]] for t in components], rng)
            ensure(
                abs(interval.pop("check_delta") - group[target]["filtered_delta"]) < 1e-12, "filtered score"
            )
            group[target].update({"filtered_" + k: v for k, v in interval.items()})
            print(
                role,
                target,
                "retained",
                group[target]["filtered_n"],
                "delta",
                group[target]["filtered_delta"],
            )


def repeat_scores(roles, omit):
    """Give the second seed two pointwise comparisons. The four original intervals stay fixed."""
    role = "scratch_repeat"
    if not any(role in group for group in roles.values()):
        return []
    common(roles)
    second = roles["choices"].get(role)
    first = roles["choices"]["scratch"]
    ensure(second and roles["math"].get(role) == second, "mismatched repeat role")
    ensure(second not in {roles["choices"][x] for x in (REFERENCE, *PRIMARY)}, "repeat must be separate")
    rows = []
    for reference in ("released", first):
        group = [
            dict(role=role, reference_model=reference, name=second, **metric)
            for suite in TASKS
            for metric in endpoints(reference, second, suite, False, None)
        ]
        attach_sensitivity(group, omit, roles=(role,), reference=reference, adjusted=False)
        rows.extend(group)
    return rows


def main():
    selection.check(selection.LOCAL)
    record = read(selection.LOCAL)
    jobs = {r["name"]: r for r in completed(strict=True)}
    models, results = compile_results(record, jobs)
    omit, receipts = common_omissions(record)
    attach_sensitivity(results, omit)
    repeats = repeat_scores(record["roles"], omit)
    for m in models:
        ensure(
            all(math.isfinite(m[k]) for k in ("text", "parameters", "pretraining")),
            "non-finite model total",
        )
        print(
            m["role"],
            m["name"],
            *[f"{k}={m[k]:.5f}" for k in ("text", "science", "gsm8k", "math500") if k in m],
        )
    for r in results:
        if "wide_low" in r:
            print(
                r["role"],
                r["task"],
                *[round(r[k] * 100, 3) for k in ("delta", "low", "high", "wide_low", "wide_high")],
            )
    write_json(
        ROOT / "audit" / "scoreboard.json",
        dict(
            selection=digest(selection.LOCAL),
            models=models,
            tests=results,
            repeat_scores=repeats,
            overlap=receipts,
            bootstrap_reps=10_000,
            wide_reps=REPS,
            wide_seed=SEED,
        ),
    )


if __name__ == "__main__":
    main()
