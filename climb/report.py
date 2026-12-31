"""Create a portable, read-only report from local metric journals and data receipts."""
import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

from climb.fetch import ROOT, SOURCES as CATALOG
from climb.repeat_effects import summarize as repeat_effects

DOMAINS = ("mean", "wikitext", "fineweb_edu", "finemath", "stackv2_edu")
FRIENDLY = {
    "baseline": "Document sampling",
    "quota": "Token quotas",
    "extended": "19-source mix",
    "repeat": "H01 + repeated documents",
    "fresh": "H01 + fresh documents",
    "curated": "Curated parent",
    "curated-clean": "Curated data",
    "baseline-shuffled": "Shuffled baseline",
}
SOURCES = {
    "algebraic": "Algebraic Stack",
    "arxiv": "arXiv",
    "code_reasoning": "OpenCodeReasoning",
    "cosmopedia": "Cosmopedia",
    "cosmo2": "Cosmopedia v2 textbooks",
    "fineweb_dedup": "FineWeb-Edu dedup",
    "finemath": "FineMath 3+",
    "finemath4": "FineMath 4+",
    "openmath2": "OpenMathInstruct-2",
    "procedural": "Generated exercises",
    "fineweb_edu": "FineWeb-Edu",
    "natural_reasoning": "NaturalReasoning",
    "nemotron_code": "Nemotron Code",
    "nemotron_math": "Nemotron Math",
    "nemotron_science": "Nemotron Science",
    "openwebmath": "OpenWebMath",
    "pes2o": "peS2o",
    "stackexchange": "Stack Exchange",
    "stackv2_edu": "Stack V2 Edu",
    "wiki": "Dolmino Wiki",
}


def read(file):
    return json.loads(file.read_text())


def journal(directory):
    path = directory / "metrics.jsonl"
    with path.open() as f:
        return [json.loads(x) for x in f if x.endswith("\n")]


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def loop_timing(rows, restarts):
    """Segment clocks stop before that update's evaluation, save and log call."""
    prior = 0.0
    accumulated = []
    for i, row in enumerate(rows):
        if i and i in restarts:
            prior = accumulated[-1]
        elapsed = (
            prior + row["time/segment_s"] + row.get("eval/seconds", 0) + row.get("time/checkpoint_s", 0)
        )
        if elapsed <= (accumulated[-1] if accumulated else 0):
            raise ValueError("nonmonotone run clock, check restart receipts")
        accumulated.append(elapsed)
    return accumulated


def curve(folder):
    info = read(folder / "run.json")
    cfg = info["config"]
    rows = journal(folder)
    if not rows or cfg["tokens"] < 1_000_000:
        return None
    if (folder / "complete.json").exists() and rows[-1]["progress/tokens"] != cfg["tokens"]:
        raise ValueError(f"bad final cursor for {folder.name}")
    if any(r["progress/step"] != i + 1 for i, r in enumerate(rows)):
        raise ValueError(f"gap or replay in {folder.name}")
    labels = sum(r["train/labels"] for r in rows)
    val = []
    train = []
    seconds = 0.0
    restarts = {read(path)["start_step"] for path in folder.glob("restart-*.json")}
    loop = loop_timing(rows, restarts)
    for i, r in enumerate(rows):
        seconds += r["speed/step_s"]
        if "val/mean_loss" in r:
            val.append(
                dict(
                    tokens=r["progress/tokens"],
                    seconds=seconds,
                    loop_seconds=loop[i],
                    **{d: r[f"val/{d}_loss"] for d in DOMAINS},
                )
            )
        if (i + 1) % 25 == 0 or i == len(rows) - 1:
            chunk = rows[max(i - 99, 0) : i + 1]
            train.append(
                [
                    r["progress/tokens"],
                    round(statistics.mean(x["train/loss"] for x in chunk), 5),
                    round(seconds, 4),
                    round(loop[i], 4),
                ]
            )
    name = folder.name
    label = FRIENDLY.get(cfg["recipe"], cfg["recipe"])
    if cfg.get("attn_res_blocks", 0):
        label += " + AttnRes"
    if cfg.get("bigram"):
        label += " + bigrams"
    if cfg.get("n_kv_heads") == 8:
        label += " · full KV"
    if cfg.get("row_order"):
        label += " · interleaved rows"
    if cfg.get("cooldown") == 0.30 and cfg["recipe"] == "extended":
        label += " · 30% cooldown"
    return dict(
        name=name,
        label=label,
        parameters=cfg["parameters"],
        n_kv_heads=cfg.get("n_kv_heads", 2),
        d_ff=cfg.get("d_ff", 1408),
        grad_above_one=sum(r["optim/grad_norm"] > 1.0 for r in rows),
        recipe=cfg["recipe"],
        lr=cfg["lr"],
        muon_lr=cfg.get("muon_lr", 0.0006),
        pack_projections=cfg.get("pack_projections", False),
        route_kernel=cfg.get("route_kernel", False),
        cooldown=cfg.get("cooldown", 0.1),
        adamw_sum=sum(r["optim/lr"] for r in rows),
        adamw_phase_two_sum=sum(r["optim/lr"] for r in rows if r.get("progress/phase") == 2),
        switch=None
        if cfg["recipe"].endswith("-shuffled") or cfg.get("initial")
        else int(cfg["tokens"] * 0.7),
        seed=cfg["seed"],
        url=info["url"],
        train=train,
        val=val,
        tokens=rows[-1]["progress/tokens"],
        steps=rows[-1]["progress/step"],
        budget=cfg["tokens"],
        parent=cfg.get("initial", {}).get("source"),
        prior_tokens=cfg.get("initial", {}).get("tokens", 0),
        lifetime_tokens=cfg.get("initial", {}).get("tokens", 0) + rows[-1]["progress/tokens"],
        updated=rows[-1]["utc"],
        labels=labels,
        allocated_gib=max(r["speed/peak_allocated_gib"] for r in rows),
        tps=statistics.median(x["speed/tokens_per_s"] for x in rows[-100:]),
        train_seconds=seconds,
        loop_seconds=loop[-1],
        loop_tps=rows[-1]["progress/tokens"] / loop[-1],
        evaluation_seconds=sum(r.get("eval/seconds", 0) for r in rows),
        save_seconds=sum(r.get("time/checkpoint_s", 0) for r in rows),
        longest_save=max(r.get("time/checkpoint_s", 0) for r in rows),
        saves=sum("time/checkpoint_s" in r for r in rows),
        extra_seconds=sum(r.get("eval/seconds", 0) + r.get("time/checkpoint_s", 0) for r in rows),
        complete=(folder / "complete.json").exists(),
        data_hash=cfg["data_hash"],
    )


def near_questions():
    from climb.near_math import checked_practice

    path = ROOT / "audit" / "near-math.json"
    if not path.exists():
        return []
    receipt = read(path)
    practice, _ = checked_practice(ROOT)
    pools = dict(receipt["pools"])
    for name, item in practice.items():
        if name in pools:
            raise ValueError("duplicate audited source")
        pools[name] = dict(records=item["records"], hits=dict(literal={}, template={}, trigrams={}))
    rows = []
    for task, total in receipt["totals"].items():
        union = set()
        for key, meta in pools.items():
            counts = {k: set(v.get(task, [])) for k, v in meta["hits"].items()}
            matched = set().union(*counts.values())
            union.update(matched)
            rows.append(
                dict(
                    task=task,
                    source=key,
                    total=total,
                    matched=len(matched),
                    records=meta["records"],
                    **{k: len(v) for k, v in counts.items()},
                )
            )
        if union != set(receipt["excluded"][task]) or not union <= set(range(total)):
            raise ValueError("inconsistent prompt exclusions")
        rows.append(dict(task=task, source="all", total=total, matched=len(union), kept=total - len(union)))
    return rows


def paired_counts(results):
    """Expose the four possible paired outcomes for a single accuracy measure."""
    if "wins" not in results and "losses" not in results:
        return {}
    total, wins, losses = results["n"], results["wins"], results["losses"]
    if (
        not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (total, wins, losses))
        or not total
    ):
        raise ValueError("invalid paired outcome counts")
    same_right = round(results["reference"] * total) - losses
    same_wrong = total - wins - losses - same_right
    if (
        min(same_right, same_wrong) < 0
        or abs(results["reference"] * total - same_right - losses) > 1e-6
        or abs(results["candidate"] * total - same_right - wins) > 1e-6
        or abs(results["delta"] * total - wins + losses) > 1e-6
    ):
        raise ValueError("paired outcomes disagree with accuracies")
    return dict(wins=wins, losses=losses, both_correct=same_right, neither_correct=same_wrong)


def pair_records():
    from climb.fetch import digest

    effects = []
    audit = ROOT / "audit"
    files = sorted((audit / "pairs").glob("*.json"))
    for file in sorted((audit / "near-math-pairs").glob("*.json")):
        if read(file)["audit"] != digest(audit / "near-math.json"):
            raise ValueError("changed prompt exclusions")
        files.append(file)
    for file in files:
        row = read(file)
        if "trimmed" in row:
            for width, details in row["trimmed"].items():
                for metric, results in details["results"].items():
                    meta = details["filter"]
                    effects.append(
                        dict(
                            reference=row["reference"],
                            candidate=row["candidate"],
                            measure="text",
                            clean=True,
                            filter=f"exclude {width}-token matches",
                            streams=" ".join(meta["streams"]),
                            metric=metric,
                            bootstrap=10000,
                            base=results["reference"],
                            value=results["candidate"],
                            delta=results["delta"],
                            low=results["low"],
                            high=results["high"],
                            labels=results.get("labels"),
                            covered=meta["domains"].get(metric, {}).get("covered"),
                        )
                    )
            continue
        if "measure" not in row:
            continue
        for metric, results in row["results"].items():
            effects.append(
                dict(
                    reference=row["reference"],
                    candidate=row["candidate"],
                    measure=row["measure"],
                    clean=row.get("clean", False),
                    filter=("filtered + " + " + ".join(row["extra_stream"]))
                    if row.get("extra_stream")
                    else row.get("filter", ""),
                    streams=" ".join(row.get("extra_stream", [])),
                    metric=metric,
                    bootstrap=row["reps"],
                    base=results["reference"],
                    value=results["candidate"],
                    delta=results["delta"],
                    low=results["low"],
                    high=results["high"],
                    questions=results.get("n"),
                    labels=results.get("labels"),
                    **paired_counts(results),
                )
            )
    return effects


def recipe_data():
    # Use the audited, realized counts. Keep unused inputs and the uncorrected
    # curated parent out of the comparison table.
    records = []
    for recipe, budget in [
        ("baseline", 500_000_000),
        ("quota", 500_000_000),
        ("curated-clean", 500_000_000),
        ("extended", 500_000_000),
        ("extended", 2_500_000_000),
        ("repeat", 500_000_000),
        ("fresh", 500_000_000),
        ("quota", 125_000_000),
        ("curated-clean", 125_000_000),
    ]:
        stream = f"{recipe}-{budget}-1337"
        folder = ROOT / "audit" / stream
        if not (folder / "summary.json").exists():
            continue
        summary = read(folder / "summary.json")
        meta = read(ROOT / "corpus" / stream / "manifest.json")
        if summary["sha256"] != meta["sha256"] or budget != summary["tokens"]:
            raise ValueError(f"stale source audit for {stream}")
        a, b = meta["phases"]
        with (folder / "shares.csv").open() as handle:
            source_rows = list(csv.DictReader(handle))
        names = sorted(source_rows, key=lambda x: -int(x["tokens"]))
        if sum(int(x["tokens"]) for x in names) != budget:
            raise ValueError(f"incorrect source total for {stream}")
        for row in names:
            key = row["source"]
            ref = CATALOG.get(key)
            url = (
                f"https://huggingface.co/datasets/{ref['repo']}/tree/{ref['rev']}"
                if ref
                else "https://github.com/lihaoxin2020/Superintelligence-1/blob/climb/73m-pilot/climb/exercises.py"
            )
            n1, n2 = int(row["phase1"]), int(row["phase2"])
            if (n1, n2) != (a["realized"].get(key, 0), b["realized"].get(key, 0)):
                raise ValueError(f"source budget mismatch in {stream}")
            records.append(
                dict(
                    stream=stream,
                    label=f"{FRIENDLY[recipe]} · {budget // 1_000_000:,}M",
                    source=key,
                    dataset=SOURCES.get(key, key),
                    url=url,
                    documents=int(row["documents"]),
                    tokens=n1 + n2,
                    phase1=n1,
                    phase2=n2,
                    phase1_pct=100 * n1 / a["tokens"],
                    phase2_pct=100 * n2 / b["tokens"],
                    total_pct=100 * (n1 + n2) / budget,
                    sha256=meta["sha256"],
                )
            )
    return records


def effort(ledger):
    """Group verified runs once by training method. A label or a draw is not an extra input."""
    rows = [r for r in ledger if r["status"] == "matched"]
    if not rows:
        return []
    for k in ("run_id", "name"):
        if len({r[k] for r in rows}) != len(rows):
            raise ValueError("duplicate training record")
    results = []
    for method in ("pretrain", "science", "math", "rejection", "preference", "rloo", "all"):
        group = [r for r in rows if method == "all" or r["method"] == method]
        if not group:
            continue
        measured = [r for r in group if r.get("gpu_kwh") is not None]
        if any(r["gpu_kwh"] < 0 or r.get("covered_s", 0) <= 0 for r in measured):
            raise ValueError("invalid energy coverage")
        results.append(
            dict(
                method=method,
                runs=len(group),
                **{
                    k: sum(r[k] for r in group)
                    for k in ("steps", "tokens", "labels", "replay", "generated", "active_s", "scalars")
                },
                metered_runs=len(measured),
                covered_s=sum(r["covered_s"] for r in measured),
                gpu_kwh=sum(r["gpu_kwh"] for r in measured) if measured else None,
            )
        )
    if sum(r["runs"] for r in results[:-1]) != len(rows):
        raise ValueError("unaccounted training method")
    return results


def numeral_records():
    """Include the independent paired arithmetic diagnostic only after online verification."""
    from climb.fetch import digest

    folder = ROOT / "audit" / "numerals-dev"
    path = folder / "results.json"
    if not path.exists():
        return [], []
    result = read(path)
    if result["source"] != digest(folder / "verified.json"):
        raise ValueError("changed number questions")
    scores = []
    for row in result["records"]:
        name = row["name"]
        base = ROOT / "runs" / name
        details = base.with_name(name + "-numerals")
        done = read(details / "complete.json")
        observed = read(details / "run.json")
        if (
            digest(details / "complete.json") != row["receipt"]
            or digest(details / "run.json") != row["run"]
            or digest(details / "answers.json") != row["answers"]
            or digest(details / "outputs.jsonl") != done["outputs"]
            or read(base / "complete.json")["checkpoint_sha256"] != row["model"]
            or observed["id"] != row["wandb"]["id"]
            or row["wandb"]["state"] != "finished"
            or row["summary"] != done["result"]
            or row["wandb"]["matched"] != len(row["summary"])
        ):
            raise ValueError("changed paired number evaluation")
        scores.append(
            dict(
                name=name,
                sha256=row["model"],
                **{k.removeprefix("pairs/"): v for k, v in row["summary"].items()},
            )
        )
    names = [r["name"] for r in scores]
    expected = {
        (names[i], names[j], metric)
        for i in range(len(names))
        for j in range(i + 1, len(names))
        for metric in ("original", "variant", "both", "parseable", "same")
    }
    effects = result["effects"]
    if (
        names != ["h-tiny-repeat", "h-tiny-numbers", "h-tiny-fresh"]
        or len(effects) != len(expected)
        or {(r["reference"], r["candidate"], r["metric"]) for r in effects} != expected
    ):
        raise ValueError("missing number comparisons")
    return scores, [dict(r, reps=result["reps"], seed=result["seed"]) for r in effects]


def fraction_records():
    from climb.fetch import digest

    rows = []
    paths = sorted((ROOT / "audit" / "fractions").glob("*.json"))
    for path in paths + sorted((ROOT / "audit" / "fractions-filtered").glob("*.json")):
        report = read(path)
        filtered = path.parent.name == "fractions-filtered"
        if filtered:
            screen = ROOT / "audit" / "near-math.json"
            if digest(screen) != report.get("screen"):
                raise ValueError("changed screening populations")
            audit = read(screen)
            original = read(ROOT / "audit" / "fractions" / path.name)
            for key in ("reference", "candidate", "pattern", "inputs", "seed", "reps"):
                if report[key] != original[key]:
                    raise ValueError("inconsistent fraction comparison")
        models = [report[k] for k in ("reference", "candidate")]
        for suite, task, n in (("dev", "gsm8k-dev", 512), ("proxy", "openmath-proxy", 1024)):
            sources = [ROOT / "runs" / (m + "-math-" + suite) for m in models]
            hashes = [digest(x / (task + ".json")) for x in sources]
            if hashes != report["inputs"][task]:
                raise ValueError("changed fraction evaluation")
            result = report["results"][task]
            if filtered:
                ids = audit["excluded"][task]
                if audit["totals"][task] != n or len(ids) != len(set(ids)) or not set(ids) <= set(range(n)):
                    raise ValueError("invalid fraction exclusions")
                n -= len(ids)
            if (
                set(result) != {"mentioned", "other", "interaction"}
                or result["mentioned"]["n"] + result["other"]["n"] != n
            ):
                raise ValueError("missing fraction questions")
            for group in ("mentioned", "other", "interaction"):
                rows.append(
                    dict(
                        reference_name=models[0],
                        candidate_name=models[1],
                        task=task,
                        filtered=filtered,
                        group=group,
                        seed=report["seed"],
                        reps=report["reps"],
                        **result[group],
                    )
                )
    return rows


def arithmetic_retention_records():
    results = []
    for size in ("initial", "expanded"):
        path = ROOT / "audit" / "arithmetic_retention" / (size + ".json")
        if not path.is_file():
            continue
        rows = read(path)
        if len(rows) != 2 or [r["kl"] for r in rows] != [0, 0.5] or any(r["size"] != size for r in rows):
            raise ValueError("wrong arithmetic retention group")
        a, b = rows
        fixed = ("parent", "source_sha256", "order", "steps", "lr", "inputs", "labels", "examples")
        if any(a[k] != b[k] for k in fixed) or b["name"] != a["name"] + "-retain":
            raise ValueError("mismatched arithmetic retention comparison")
        extra = path.with_name("expanded-weaker.json")
        if size == "expanded" and extra.exists():
            combined = read(extra)
            if len(combined) != 4 or combined[:2] != rows or a["text_change"] < 0.1:
                raise ValueError("changed arithmetic comparison")
            for row, weight, name in zip(
                combined[2:], (0.05, 0.005), ("h-retain-050", "h-retain-005"), strict=True
            ):
                shared = (*fixed, "size", "replay_positions", "replay_targets")
                if row["name"] != name or row["kl"] != weight or any(row[k] != b[k] for k in shared):
                    raise ValueError("changed replay budget")
            rows = combined
        for row in rows:
            model = read(ROOT / "runs" / row["name"] / "complete.json")
            if (
                row["sha256"] != model["checkpoint_sha256"]
                or row["source_sha256"] != model["source"]["sha256"]
            ):
                raise ValueError("changed arithmetic retention model")
        results.extend(rows)
    return results


def time_trade_records():
    """Keep the four budgets separate and tie all 24 contrasts to their overlap audit."""
    from climb.fetch import digest
    file = ROOT / "audit" / "time_trade.json"
    if not file.exists():
        return [], []
    from climb.time_trade import CONTRASTS, NAMES, SUITES

    data = read(file)
    rows = data["models"]
    contrasts = data["contrasts"]
    required = {
        (suite, filtered, name)
        for _, suite, _ in SUITES
        for filtered in (True, False)
        for name in CONTRASTS
    }
    if (
        tuple(r["name"] for r in rows) != NAMES
        or data["screen"] != digest(ROOT / "audit" / "near-math.json")
        or len(contrasts) != len(required)
        or {(r["task"], r["filtered"], r["comparison"]) for r in contrasts} != required
    ):
        raise ValueError("incomplete pretraining and practice comparison")
    for row in rows:
        model = read(ROOT / "runs" / row["name"] / "complete.json")
        parent = read(ROOT / "runs" / row["parent"] / "complete.json")
        if row["sha256"] != model["checkpoint_sha256"] or not (
            row["source_sha256"] == model["source"]["sha256"] == parent["checkpoint_sha256"]
        ):
            raise ValueError("different weights in pretraining and practice comparison")
    return rows, [dict(r, reps=data["reps"], seed=data["seed"]) for r in contrasts]


def lesson_records(key):
    expected = {"arithmetic_ladder": 9, "lessons": 5, "practice_budget": 3, "fit_rates": 4}[key]
    path = ROOT / "audit" / (key + ".json")
    if not path.is_file():
        return []
    data = read(path)
    rows = data["models"] if key == "lessons" else data
    if len(rows) != expected or len({r["name"] for r in rows}) != expected:
        raise ValueError("incomplete arithmetic comparison")
    for row in rows:
        model = read(ROOT / "runs" / row["name"] / "complete.json")
        if (
            row["sha256"] != model["checkpoint_sha256"]
            or row["source_sha256"] != model["source"]["sha256"]
            or row["parent"] != model["source"]["source"]
        ):
            raise ValueError("changed arithmetic model")
    if key == "arithmetic_ladder":
        for field in ("order", "steps", "inputs", "labels", "examples"):
            if len({row[field] for row in rows}) != 1:
                raise ValueError("unmatched arithmetic lessons")
    elif key == "fit_rates":
        import math
        from climb.fit_rates import MODELS, GROUPS

        if {r["name"] for r in rows} != set(MODELS) or len({r["order"] for r in rows}) != 1:
            raise ValueError("different arithmetic lessons")
        for row in rows:
            parent, rate = MODELS[row["name"]]
            if (
                row["parent"] != parent
                or not math.isclose(row["lr"], rate, rel_tol=1e-12)
                or not math.isclose(row["perplexity_ratio"], math.exp(row["text"] - row["before"]))
                or sum(row[k + "_n"] for k in GROUPS) != 72_903_699
                or any(
                    not math.isclose(row[k + "_relative"] * row[k + "_before"], row[k + "_change"])
                    for k in GROUPS
                )
            ):
                raise ValueError("different fine-tuning schedule or displacement")
    elif key == "practice_budget":
        if len({r["source_sha256"] for r in rows}) != 1 or any(
            abs(rows[1][k] / rows[2][k] - 1) > 0.025 for k in ("inputs", "labels")
        ):
            raise ValueError("unmatched practice budgets")
    elif data["practice"] != rows[0]["name"]:
        raise ValueError("unexpected first lesson")
    return rows


def trace_records():
    from climb.trace_checks import GROUPS, KINDS

    path = ROOT / "audit" / "trace_checks.json"
    if not path.exists():
        return [], []
    records = read(path)
    totals = {}
    size = {"gsm8k-dev": 512, "openmath-proxy": 1024}
    for row in records["counts"]:
        name, task = row["name"], row["task"]
        if (name, task) in totals or task not in size or row["n"] != size[task]:
            raise ValueError("unexpected trace coverage")
        if read(ROOT / "runs" / name / "complete.json")["checkpoint_sha256"] != row["sha256"]:
            raise ValueError("different trace weights")
        values = [row[k + "_" + result] for k in KINDS for result in ("right", "wrong")]
        if min(values) < 0 or sum(values) != row["n"] or sum(values[::2]) != row["correct"]:
            raise ValueError("incorrect trace counts")
        totals[name, task] = row
    seen = set()
    for row in records["changes"]:
        a, b, task = row["reference"], row["candidate"], row["task"]
        x, y = totals[a, task], totals[b, task]
        seen.add((a, b, task))
        for group in GROUPS:
            n, gains, losses = [row[group + "_" + suffix] for suffix in ("n", "gains", "losses")]
            if min(gains, losses) < 0 or gains + losses > n:
                raise ValueError("impossible trace transitions")
        change = sum(row[g + "_gains"] - row[g + "_losses"] for g in GROUPS)
        if (
            sum(row[g + "_n"] for g in GROUPS) != row["n"]
            or row["n"] != size[task]
            or row["both_n"] + row["lost_n"] != x["balanced_right"] + x["balanced_wrong"]
            or row["both_n"] + row["new_n"] != y["balanced_right"] + y["balanced_wrong"]
            or change != row["delta"]
            or change != y["correct"] - x["correct"]
        ):
            raise ValueError("incorrect trace changes")
    if (
        len(totals) != 20
        or len({n for n, _ in totals}) != 10
        or len(seen) != 12
        or len(records["changes"]) != 12
        or len({(a, b) for a, b, _ in seen}) != 6
    ):
        raise ValueError("incomplete development trace study")
    return records["counts"], records["changes"]


def ranking_records():
    models, effects = [], []
    for path in sorted((ROOT / "audit" / "ranking").glob("*.json")):
        data = read(path)
        if data["parent"] != path.stem or len(data["models"]) != 4 or len(data["effects"]) != 20:
            raise ValueError("incomplete science comparison")
        for row in data["models"]:
            model = read(ROOT / "runs" / row["name"] / "complete.json")
            if row["sha256"] != model["checkpoint_sha256"] or row["parent"] != path.stem:
                raise ValueError("changed science model")
            models.append(row)
        effects.extend(
            dict(r, parent=path.stem, reps=data["reps"], seed=data["seed"]) for r in data["effects"]
        )
    return models, effects


def visit_records():
    path = ROOT / "audit" / "visits.json"
    if not path.is_file():
        return []
    rows = read(path)
    if (
        len(rows) != 4
        or len({r["question_set"] for r in rows[:3]}) != 1
        or any(r["attempts"] != 131072 or r["steps"] != 256 for r in rows)
    ):
        raise ValueError("incomplete visit comparison")
    for row in rows:
        model = read(ROOT / "runs" / row["name"] / "complete.json")
        if model["checkpoint_sha256"] != row["sha256"]:
            raise ValueError("changed visit model")
    return rows


def explanation_records():
    """Only aggregate development outcomes enter the downloadable tables."""
    from climb.fetch import digest

    rows, effects = [], []
    for file in sorted((ROOT / "audit" / "explanations").glob("*.json")):
        record = read(file)
        if (
            record["parent"] != file.stem
            or record["excluded_digest"] != digest(ROOT / "audit" / "near-math.json")
            or len(record["models"]) != 4
            or len(record["contrasts"]) != 16
        ):
            raise ValueError("incomplete explanation comparison")
        for i, item in enumerate(record["models"]):
            if read(ROOT / "runs" / item["name"] / "complete.json")["checkpoint_sha256"] != item["sha256"]:
                raise ValueError("changed explanation model")
            row = dict(item)
            row.update(parent=file.stem, short_originals=bool(i % 2), short_rewrites=i >= 2)
            for task in ("gsm8k-dev", "openmath-proxy"):
                details = row.pop(task)
                for k, v in details.items():
                    row[task + "/" + k] = v
            rows.append(row)
        effects.extend(dict(r, reps=record["reps"], seed=record["seed"]) for r in record["contrasts"])
    return rows, effects


def science_retention(fits, effects, ledger):
    """Matched science updates with and without replay, each compared to its own parent."""
    verified = {r["name"]: r["checkpoint"] for r in ledger if r["status"] == "matched"}
    observed = {r["name"]: r for r in fits if verified.get(r["name"]) == r["checkpoint"]}
    direct = {
        (r["reference"], r["candidate"], r["measure"], r["metric"]): r
        for r in effects
        if not r["clean"] and not r.get("filter") and not r.get("streams")
    }
    results = []
    for parent, ordinary, kept in (
        ("released", "r01-science", "r02-science"),
        ("h01-mix-73m-2500m", "h01-science", "h01-science-retain"),
    ):
        if any(k not in observed for k in (ordinary, kept)):
            continue
        a, b = observed[ordinary], observed[kept]
        same = (
            "source",
            "method",
            "lr",
            "pools",
            "epochs",
            "parameters",
            "steps",
            "positions",
            "examples",
            "labels",
            "route_kernel",
        )
        if any(a[k] != b[k] for k in same) or a["method"] != "science":
            raise ValueError("unmatched science training")
        if a["retain_kl"] or a["replay_positions"] or a["replay_targets"] or b["retain_kl"] != 2:
            raise ValueError("wrong science retention arms")
        if b["replay_positions"] != 2048 * b["steps"] or b["replay_targets"] != 256 * b["steps"]:
            raise ValueError("wrong retention budget")
        pair = []
        for k, run in ((ordinary, a), (kept, b)):
            text = direct.get((parent, k, "text", "mean"))
            dev = direct.get((parent + "-dev", k + "-dev", "dev", "science"))
            if text is None or dev is None:
                break
            row = dict(
                parent=parent,
                name=k,
                kl=run["retain_kl"],
                seconds=run["train_seconds"],
                steps=run["steps"],
                examples=run["examples"],
                replay_positions=run["replay_positions"],
                replay_targets=run["replay_targets"],
            )
            for key, scale, record in (("text", 1, text), ("science_pp", 100, dev)):
                for field in ("base", "value", "delta", "low", "high"):
                    row[key + "_" + field] = scale * record[field]
            pair.append(row)
        if len(pair) == 2:
            if any(pair[0][k] != pair[1][k] for k in ("text_base", "science_pp_base")):
                raise ValueError("retention comparisons use different parent scores")
            results.extend(pair)
    return results


def intervention_table(effects, pooled, ledger):
    """Only direct, unfiltered 500M comparisons. Do not sum effects from different parents."""
    import math

    arms = [
        ("Token quotas", "a", "b"),
        ("More math in the mix", "b", "c"),
        ("Shuffle whole documents", "a01", "f01"),
        ("Tune optimizer rates", "b01", "g08"),
        ("Five-block AttnRes", "b01", "d01"),
        ("AttnRes with tuned rates", "g08", "g09"),
        ("Trade MLP width for bigrams", "b01", "e01"),
        ("Spread adjacent sequences", "g08", "i01"),
        ("Spread sequences with AttnRes", "g09", "l01"),
        ("Switch to the 19-source mix", "g09", "k01"),
    ]
    pilots = {}
    wanted = {
        arm + s for _, a, b in arms for arm in (a, b) for s in (("01", "02") if len(arm) == 1 else ("",))
    }
    for job in ledger:
        if job["method"] == "pretrain" and job["tokens"] == 500_000_000 and job["status"] == "matched":
            key = job["name"].partition("-")[0]
            if key not in wanted:
                continue
            if key in pilots:
                raise ValueError("ambiguous 500M pilot name")
            pilots[key] = job
    scores = {}
    for row in effects:
        if row["clean"] or row.get("filter") or row.get("streams"):
            continue
        if (row["measure"], row["metric"]) not in {("text", "mean"), ("dev", "science")}:
            continue
        a, b = [row[k].removesuffix("-dev") for k in ("reference", "candidate")]
        scores[a, b, row["metric"]] = row
    means = {(d["reference_arm"], d["candidate_arm"], d["metric"]): d for d in pooled}
    out = []
    for label, left, right in arms:
        several = len(left) == 1
        pairs = [(left + s, right + s) for s in ("01", "02")] if several else [(left, right)]
        if not all(k in pilots for pair in pairs for k in pair):
            continue
        named = [(pilots[a]["name"], pilots[b]["name"]) for a, b in pairs]
        for a, b in pairs:
            if pilots[a]["seed"] != pilots[b]["seed"]:
                raise ValueError("different seeds in a paired comparison")
        if len({pilots[a]["seed"] for a, _ in pairs}) != len(pairs):
            raise ValueError("duplicate seed in pooled comparison")
        if not all((a, b, m) in scores for a, b in named for m in ("mean", "science")):
            continue
        if several and not all((left, right, m) in means for m in ("mean", "science")):
            continue
        metrics = []
        for m in ("mean", "science"):
            individual = [scores[a, b, m] for a, b in named]
            stats = means[left, right, m] if several else individual[0]
            if not math.isclose(
                stats["delta"], statistics.mean(x["delta"] for x in individual), abs_tol=1e-8
            ):
                raise ValueError("inconsistent pair estimate")
            metrics.append(stats)
        text, questions = metrics
        out.append(
            dict(
                change=label,
                comparison=f"{left.upper()} → {right.upper()}",
                reference=" ".join(a for a, _ in named),
                candidate=" ".join(b for _, b in named),
                seeds=len(pairs),
                loss_change=text["delta"],
                perplexity_drop_pct=-100 * math.expm1(text["delta"]),
                perplexity_low=-100 * math.expm1(text["high"]),
                perplexity_high=-100 * math.expm1(text["low"]),
                science_change_pp=100 * questions["delta"],
                science_low=100 * questions["low"],
                science_high=100 * questions["high"],
            )
        )
    return out


def data_seed_pairs():
    counts = []
    for path in sorted((ROOT / "audit" / "seeds").glob("*.json")):
        study = read(path)
        for name, sha in study["models"].items():
            if read(ROOT / "runs" / name / "complete.json")["checkpoint_sha256"] != sha:
                raise ValueError("seed comparison used a different model")
        for metric, row in study["results"].items():
            counts.append(
                dict(
                    reference_arm=study["reference"],
                    candidate_arm=study["candidate"],
                    metric=metric,
                    resamples=study["reps"],
                    **row,
                )
            )
    return counts


def gradient_blocks(rows, name):
    """Summarize disjoint groups of updates, retaining the last four steps."""
    if len(rows) != 954 or any(row["progress/step"] != i for i, row in enumerate(rows, 1)):
        raise ValueError("incomplete pilot history")
    output = []
    for i in range(0, len(rows), 25):
        values = [row["optim/grad_norm"] for row in rows[i : i + 25]]
        output.append(
            dict(
                name=name,
                first=i + 1,
                last=i + len(values),
                norm_median=statistics.median(values),
                above_threshold=sum(v > 1.0 for v in values),
            )
        )
    return output


def rate_confirmation():
    path = ROOT / "audit" / "rate-confirmation.json"
    if not path.exists():
        return [], []
    table = read(path)
    if len(table["arms"]) != 4 or len(table["effects"]) != 5:
        raise ValueError("missing comparison")
    for model in table["arms"]:
        folder = ROOT / "runs" / model["name"]
        final = read(folder / "complete.json")
        score = read(folder.parent / (folder.name + "-dev") / "complete.json")["metrics"]
        if (
            model["checkpoint"] != final["checkpoint_sha256"]
            or model["mean_loss"] != final["val/mean_loss"]
            or table["data_hash"] != final["sha256_data"]
            or abs(model["science"] - score["science/score"]) > 1e-8
        ):
            raise ValueError("changed rate confirmation input")
    effects = [
        dict(effect=key, domain=domain, **value)
        for key, entries in table["effects"].items()
        for domain, value in entries.items()
    ]
    return table["arms"], effects


def training_intervals(repeated, fresh):
    """Form label-weighted intervals ending at each common text validation."""
    if not repeated or len(repeated) != len(fresh):
        raise ValueError("both complete histories required")
    same = (
        "progress/step",
        "progress/tokens",
        "train/labels",
        "optim/lr",
        "optim/muon_lr",
        "runtime/micro",
        "runtime/accumulation",
    )
    result = []
    previous = start = labels = 0
    sums = [0.0, 0.0]
    for step, (a, b) in enumerate(zip(repeated, fresh, strict=True), 1):
        if a["progress/step"] != step or any(a[k] != b[k] for k in same):
            raise ValueError("continuation histories differ in batches or rates")
        tokens = a["progress/tokens"]
        n = a["train/labels"]
        if not 0 < n <= tokens - previous:
            raise ValueError("invalid label count")
        previous = tokens
        labels += n
        for i, row in enumerate((a, b)):
            sums[i] += row["train/loss"] * n
        key = "val/mean_loss"
        if (key in a) != (key in b):
            raise ValueError("different validation schedules")
        if key not in a:
            continue
        left, right = (s / labels for s in sums)
        result.append(
            dict(
                start=start,
                tokens=tokens,
                end_step=step,
                labels=labels,
                repeated_train=left,
                fresh_train=right,
                train_gap=right - left,
                repeated_val=a[key],
                fresh_val=b[key],
                val_gap=b[key] - a[key],
            )
        )
        start = tokens
        labels = 0
        sums = [0.0, 0.0]
    if labels:
        raise ValueError("missing final validation")
    return result


def continuation_loss(points):
    if len(points) < 7:
        return []
    from climb.fetch import digest
    from climb.trajectory import CHILDREN

    histories = []
    for name, point in zip(CHILDREN, points[5:], strict=True):
        folder = ROOT / "runs" / name
        proof = read(ROOT / "audit" / "runs" / (name + "-online.json"))
        if (
            name != point["name"]
            or proof["sha256"] != point["checkpoint"]
            or proof["metrics"] != digest(folder / "metrics.jsonl")
        ):
            raise ValueError("wrong continuation training journal")
        histories.append(journal(folder))
    intervals = training_intervals(*histories)
    if intervals[-1]["tokens"] != 500_000_000 or sum(x["labels"] for x in intervals) != 499_523_019:
        raise ValueError("incorrect continuation budget")
    return intervals


def science_timeline():
    from climb.fetch import digest

    path = ROOT / "audit" / "trajectory.json"
    if not path.is_file():
        return [], [], []
    doc = read(path)
    points = doc["points"]
    patterns = doc["patterns"]
    changes = doc["changes"]
    if (
        len(points) != (7 if doc["continuations"] else 5)
        or len(patterns) != 3
        or len(changes) != (7 if doc["continuations"] else 4)
    ):
        raise ValueError("incomplete trajectory")
    lookup = {v["name"]: v for v in points}
    if len(lookup) != len(points):
        raise ValueError("repeated trajectory weights")
    for item in points:
        query = item["name"] + "-dev"
        root = ROOT / "runs" / query
        proof = read(ROOT / "audit" / "evaluations" / (query + "-online.json"))
        dev = read(root / "complete.json")
        if (
            item["checkpoint"] != dev["model"]["sha256"]
            or item["step"] != dev["model"]["step"]
            or item["checkpoint"] != proof["sha256"]
            or proof["metrics"] != digest(root / "metrics.jsonl")
            or abs(item["science"] - dev["metrics"]["science/score"]) > 1e-10
            or any(
                digest(root / (task + ".json")) != checksum
                for task, checksum in proof["predictions"].items()
            )
        ):
            raise ValueError("trajectory evaluation changed")
    for r in patterns:
        if r["n"] != sum(r[k] for k in ("always", "never", "gained", "lost", "changed_twice_or_more")):
            raise ValueError("incomplete trajectory counts")
    for x in changes:
        a, b = (lookup[x[key]] for key in ("reference", "candidate"))
        if x["n"] != sum(r["n"] for r in patterns) or abs(b["science"] - a["science"] - x["delta"]) > 1e-10:
            raise ValueError("inconsistent trajectory scores")
    if doc["selection"]:
        for arm in doc["selection"]["arms"]:
            name = arm["name"]
            lookup[name].update(
                {k: v for k, v in arm.items() if k != "name"}, selected=name == doc["selection"]["winner"]
            )
    return points, patterns, changes


def interleaved_rows():
    """Keep the matched 64-step windows, original journal values and input proof together."""
    from climb.fetch import digest

    folder = ROOT / "audit" / "spike-probe"
    if not (folder / "row-effect.json").is_file():
        return [], []
    record = read(folder / "row-effect.json")
    source = read(folder / "row-plan.json")
    jobs = record["runs"]
    if (
        record["inputs"] != digest(folder / "row-plan.json")
        or [r["interleaved"] for r in jobs] != [False, True]
        or len({r["name"] for r in jobs}) != 2
    ):
        raise ValueError("changed input or wrong arms in the row comparison")
    stats, traces = [], []
    groups = {str(e["step"]): e for e in source["examples"]}
    for job in jobs:
        run = ROOT / "runs" / job["name"]
        final = read(run / "complete.json")
        dev = read(run.parent / (run.name + "-dev") / "complete.json")
        if (
            final["checkpoint_sha256"] != job["checkpoint"]
            or final["sha256_data"] != source["sha256"]
            or final["val/mean_loss"] != job["loss"]
            or dev["metrics"]["science/score"] != job["science"]
            or digest(run / "metrics.jsonl") != job["history"]
            or set(job["groups"]) != {*groups, "all_changed"}
        ):
            raise ValueError("stale row comparison")
        raw = journal(run)
        common = {k: v for k, v in job.items() if k not in ("traces", "groups")}
        for key, values in job["groups"].items():
            stats.append(dict(**common, group=key, **values))
        index = 0
        for key, g in groups.items():
            block = job["traces"][index : index + len(g["labels_by_step"])]
            if len(block) != g["last"] - g["first"] + 1:
                raise ValueError("incomplete block")
            for i, r in enumerate(block):
                step = g["first"] + i
                saved = raw[step - 1]
                n = (
                    g["labels_by_step"][i]
                    if job["interleaved"]
                    else g["fragment_labels"] * (step == g["step"])
                )
                if (
                    r["step"] != step
                    or str(r["original_step"]) != key
                    or r["document_labels"] != n
                    or r["norm"] != saved["optim/grad_norm"]
                    or r["loss"] != saved["train/loss"]
                    or r["labels"] != saved["train/labels"]
                    or r["fraction"] != n / saved["train/labels"]
                ):
                    raise ValueError("stale fragment trace")
                traces.append(dict(name=job["name"], interleaved=job["interleaved"], **r))
            index += len(block)
        if index != len(job["traces"]):
            raise ValueError("extra steps in trace")
    return stats, traces


def spike_rows():
    from climb.fetch import digest

    folder = ROOT / "audit" / "spike-probe"
    if not (folder / "results.json").exists():
        return [], []
    results = read(folder / "results.json")
    if digest(folder / "inputs.json") != results["inputs"]:
        raise ValueError("content statistics changed")
    inputs = read(folder / "inputs.json")["rows"]
    observations = []
    for model in results["runs"]:
        path = ROOT / "runs" / model["name"]
        records = journal(path)
        for v in model["observations"]:
            step = v["step"]
            b = inputs[step - 1]
            if records[step - 1]["optim/grad_norm"] != v["norm"] or step != b["step"]:
                raise ValueError("changed gradient")
            fields = (
                "labels",
                "documents",
                "source",
                "top_share",
                "max_id_share",
                "byte_share",
                "repeat_share",
            )
            observations.append(
                dict(
                    name=model["name"],
                    url=model["url"],
                    median=model["median"],
                    n=model["n"],
                    **v,
                    **{k: b[k] for k in fields},
                )
            )
    replay = []
    for prefix in ("g08", "g09"):
        directory = ROOT / "runs" / (prefix + "-gradient-f64")
        verification = folder / (directory.name + "-online.json")
        if not verification.exists():
            continue
        receipt = read(verification)
        info = read(directory / "run.json")
        payload = read(directory / "complete.json")
        if (
            receipt["sha256"] != digest(directory / "complete.json")
            or receipt["run"] != digest(directory / "run.json")
            or info["id"] != receipt["wandb"]["id"]
            or results["inputs"] != payload["config"]["dataset_stats"]
        ):
            raise ValueError("stale gradient replay")
        for step, row in payload["results"].items():
            frozen = 750 if prefix == "g08" else int(step) - 1
            snapshot = payload["config"]["checkpoints"][str(frozen)]
            replay.append(
                dict(
                    name=snapshot["parent"],
                    url=info["url"],
                    step=int(step),
                    weights=frozen,
                    checkpoint=snapshot["sha256"],
                    **row,
                )
            )
    return observations, replay


def rate_study():
    path = ROOT / "audit" / "rates.json"
    if not path.exists():
        return [], [], []
    data = read(path)
    gradients = []
    for row in data["pilots"]:
        final = read(ROOT / "runs" / row["name"] / "complete.json")
        if (row["checkpoint"], data["data_hash"], row["mean_954"]) != (
            final["checkpoint_sha256"],
            final["sha256_data"],
            final["val/mean_loss"],
        ):
            raise ValueError("optimizer study used a different model, stream or score")
        blocks = gradient_blocks(journal(ROOT / "runs" / row["name"]), row["name"])
        if sum(x["above_threshold"] for x in blocks) != row["above_threshold"]:
            raise ValueError("pilot clipping counts changed")
        gradients.extend(blocks)
    effects = [
        dict(effect=key, domain=domain, **value)
        for key, entries in data["effects"].items()
        for domain, value in entries.items()
    ]
    return data["pilots"], effects, gradients


def ten_billion_plan(recipes):
    """A proposed allocation. No source files or training inputs are created."""
    stream = "extended-2500000000-1337"
    selection = [r for r in recipes if r["stream"] == stream]
    if not selection:
        return []
    manifest = read(ROOT / "corpus" / stream / "manifest.json")
    output = []
    for row in selection:
        source = row["source"]
        phase1, phase2 = 4 * row["phase1"], 4 * row["phase2"]
        # Keep the number of templated exercises at the tested file's allocation.
        if source == "procedural":
            phase2 -= 90_000_000
        elif source == "cosmo2":
            phase2 += 90_000_000
        total = phase1 + phase2
        if not 0 <= phase2 <= 3_000_000_000:
            raise ValueError("invalid second phase in proposed plan")
        supply = manifest["pools"][source]["tokens"]
        output.append(
            dict(
                source=source,
                dataset=row["dataset"],
                url=row["url"],
                phase1=phase1,
                phase2=phase2,
                target=total,
                phase1_pct=phase1 / 70_000_000,
                phase2_pct=phase2 / 30_000_000,
                total_pct=total / 100_000_000,
                available_before_cross_source_check=supply,
                minimum_shortfall=max(0, total - supply),
            )
        )
    if (
        sum(r["phase1"] for r in output) != 7_000_000_000
        or sum(r["phase2"] for r in output) != 3_000_000_000
    ):
        raise ValueError("proposed budget mismatch")
    return sorted(output, key=lambda r: -r["target"])


def reading_records():
    path = ROOT / "audit" / "reading-comparison.json"
    if not path.is_file():
        return []
    from climb import reading

    receipt = read(path)
    plan = reading.plan()
    if plan != receipt["plan"] or receipt["limit"] != 0.05:
        raise ValueError("reading plan changed")
    rows = receipt["rows"]
    for row in rows:
        checkpoint = read(ROOT / "runs" / row["name"] / "complete.json")
        if checkpoint["checkpoint_sha256"] != row["sha256"]:
            raise ValueError("reading model changed")
    if reading.select(rows, plan) != rows:
        raise ValueError("reading decision changed")
    return rows


def official_scores():
    from climb.fetch import digest

    path = ROOT / "audit" / "scoreboard.json"
    if not path.exists():
        return [], []
    scores = read(path)
    ticket = ROOT / "audit" / "selection.json"
    if digest(ticket) != scores["selection"]:
        raise ValueError("the frozen test selection has changed")
    frozen = read(ticket)
    if "overlap" in scores:
        from climb.near_math import check_training_sets

        checks = check_training_sets(ROOT, frozen["models"])
        for suffix in ("math", "science"):
            checks[suffix] = digest(ROOT / "audit" / f"near-{suffix}.json")
        if checks != scores["overlap"]:
            raise ValueError("prompt checks changed after scoring")
    models = scores["models"]
    tests = scores["tests"]
    if [r["role"] for r in models[:3]] != ["reference", "scratch", "derivative"]:
        raise ValueError("expected three headline models")
    expected = {r["model"] for r in frozen["runs"].values()}
    if {r["name"] for r in models} != expected or {r["name"] for r in tests} != expected:
        raise ValueError("missing or additional test model")
    for r in models:
        if r["weights"] != frozen["models"][r["name"]]["sha256"]:
            raise ValueError("model changed from selection")
    widths = {(r["role"], r["task"]) for r in tests if "wide_low" in r}
    if widths != {(family, task) for family in ("scratch", "derivative") for task in ("science", "gsm8k")}:
        raise ValueError("missing adjusted intervals")
    return models, tests


def repeat_records(tests):
    """Publish paired seed comparisons only after reconciling them with the final receipts."""
    if not tests:
        return [], []
    from climb.fetch import digest

    root = ROOT / "audit"
    record = read(root / "selection.json")
    roles = record["roles"]
    if "scratch_repeat" not in roles["choices"]:
        return [], []
    first, second = (roles["choices"][k] for k in ("scratch", "scratch_repeat"))
    plan = root / "repeat-recipe.json"
    proof = read(root / "repeat-recipe-verified.json")
    if proof["plan"] != digest(plan) or read(plan)["finalists"] != digest(root / "finalists.json"):
        raise ValueError("repetition plan changed")
    for role, name in (("primary", first), ("repeat", second)):
        if proof[role]["name"] != name or proof[role]["sha256"] != record["models"][name]["sha256"]:
            raise ValueError("repeat model changed")
    rows = read(root / "scoreboard.json")["repeat_scores"]
    scores = {(t["name"], t["task"]): t for t in tests}
    tasks = {t["task"] for t in tests if t["name"] == first}
    pairs = {(name, task) for name in ("released", first) for task in tasks}
    if len(rows) != len(pairs) or {(r["reference_model"], r["task"]) for r in rows} != pairs:
        raise ValueError("missing repeat comparison")
    for row in rows:
        a, b = row["reference_model"], row["name"]
        left, right = (scores[n, row["task"]] for n in (a, b))
        if b != second or row["candidate"] != right["candidate"] or row["reference"] != left["candidate"]:
            raise ValueError("incorrect repeat scores")
        if "wide_low" in row or "filtered_wide_low" in row or "filtered_low" not in row:
            raise ValueError("repeat interval settings")
        if a == first:
            if (
                row["filtered_reference"] != left["filtered_candidate"]
                or row["excluded"] != left["excluded"]
            ):
                raise ValueError("different prompt filter")
        elif any(row[k] != right[k] for k in ("delta", "low", "high")):
            raise ValueError("different paired comparison")
    return rows, proof["history"]


def specialist_records():
    rows = []
    for path in sorted((ROOT / "audit" / "shortlist").glob("*.json")):
        decision = read(path)
        if decision["base"] != path.stem:
            raise ValueError("wrong parent in selection record")
        expected = {decision["selection"][field] for field in ("science", "math")}
        selected = {r["name"] for r in decision["rows"] if r["selected"] and r["eligible"]}
        if selected != expected or len(selected) != 2:
            raise ValueError("wrong specialists selected")
        for r in decision["rows"]:
            if (
                r["base"] != path.stem
                or r["sha256"] != read(ROOT / "runs" / r["name"] / "complete.json")["checkpoint_sha256"]
            ):
                raise ValueError("changed specialist")
            rows.append(r)
    return rows


def earlier_passages():
    from climb.fetch import digest

    folder = ROOT / "audit" / "continuation"
    if not (folder / "verified.json").is_file() or not (folder / "passages.json").is_file():
        return []
    verification = read(folder / "verified.json")
    audit = read(folder / "passages.json")
    if (
        verification["selection"] != digest(folder / "paired.json")
        or audit["source"] != verification["selection"]
        or not verification["matched_masks"]
        or audit["width"] != 64
    ):
        raise ValueError("continuation plan changed")
    for name, sha in verification["hashes"].items():
        summary = read(ROOT / "audit" / f"{name}-500000000-1337" / "summary.json")
        if sha != summary["sha256"] or summary["labels"] != verification["labels"]:
            raise ValueError("continuation data changed")
    records = audit["stats"]
    if any(r["repeat"] != r["n"] or r["fresh"] > r["repeat"] for r in records):
        raise ValueError("failed repeated passage control")
    total = next(r for r in records if r["source"] == "all")
    if any(sum(r[k] for r in records if r["source"] != "all") != total[k] for k in ("n", "fresh")):
        raise ValueError("incorrect passage totals")
    return [
        dict(
            dataset=SOURCES.get(r["source"], "All sources"),
            documents=verification["documents"],
            labels=verification["labels"],
            width=audit["width"],
            **r,
        )
        for r in records
    ]


def passages(recipes):
    """Only expose data associated with the same verified training streams."""
    identities = {r["stream"]: (r["sha256"], r["label"]) for r in recipes}
    counts, transfers = [], []
    for path in sorted((ROOT / "audit" / "repetition").glob("*.json")):
        record = read(path)
        key = record["stream"]
        sha, label = identities[key]
        if sha != record["sha256"]:
            raise ValueError("unverified repetition scan")
        header = dict(stream=key, label=label, width=record["width"], sha256=sha)
        groups = record["groups"]
        for field in ("n", "earlier_doc", "same_source", "other_source", "within_document"):
            if groups["all"][field] != sum(v[field] for k, v in groups.items() if k != "all"):
                raise ValueError("window count mismatch")
        if sum(t["n"] for t in record["pairs"]) != groups["all"]["other_source"]:
            raise ValueError("cross-source counts")
        for source, row in groups.items():
            counts.append(dict(**header, source=source, eligible_in_stream=record["eligible"], **row))
        for pair in record["pairs"]:
            transfers.append(dict(**header, **pair))
    for rows in (counts, transfers):
        rows.sort(key=lambda r: (r["width"], r["stream"]))
    return counts, transfers


def microbatch_replays():
    """Only compare microbatch sizes for replays with the same kernel and optimizer path."""
    out = []
    for file in sorted((ROOT / "audit" / "replays").glob("*.json")):
        record = read(file)
        base, trial = record["reference"], record["replay"]
        if (
            base["micro"] == trial["micro"]
            or trial.get("varlen_capacity") is not None
            or trial.get("route_kernel")
            or trial.get("pack_projections")
            or trial.get("loss_kernel")
        ):
            continue
        setup = read(ROOT / "runs" / base["name"] / "training.json")["args"]
        if not (
            setup["compile"]
            and not setup.get("route_kernel")
            and not setup.get("pack_projections")
            and not setup.get("loss_kernel")
            and setup.get("dynamic_muon")
            and trial.get("dynamic_muon")
            and base["captured_steps"] == base["steps"]
        ):
            continue
        out.append(
            dict(
                source=base["name"],
                replay=trial["name"],
                url=trial["url"],
                start=record["start_step"],
                end=record["end_step"],
                measured_tokens=record["measured_tokens"],
                checkpoint=record["checkpoint"],
                before=base["micro"],
                after=trial["micro"],
                base_tps=base["aggregate_tps"],
                replay_tps=trial["aggregate_tps"],
                speedup=record["speedup"],
                median_speedup=record["median_speedup"],
                max_loss_gap=record["max_loss_gap"],
                base_peak=base["peak_gib"],
                replay_peak=trial["peak_gib"],
                base_reserved=base["reserved_gib"],
                replay_reserved=trial["reserved_gib"],
            )
        )
    return out


def verified_profiles(directory="paired_replays"):
    """Only publish matched checks with all measured and warmup rows verified."""
    results = []
    for file in sorted((ROOT / "audit" / directory).glob("*-online.json")):
        pair = read(file)
        left, right = pair["reference"], pair["candidate"]
        if any(side["server_rows"] != pair["warmup"] + pair["measure"] for side in (left, right)):
            raise ValueError("incomplete W&B speed comparison")
        row = {k: v for k, v in pair.items() if k not in ("reference", "candidate", "changed")}
        row["changed"] = ", ".join(pair["changed"])
        for prefix, item in (("base", left), ("trial", right)):
            row.update({prefix + "_" + k: v for k, v in item.items()})
        results.append(row)
    return sorted(results, key=lambda r: (r["base_name"], r["trial_name"]))


def pair_features():
    folder = ROOT / "audit" / "pair_usage"
    magnitudes, exposure = [], []
    if not (folder / "usage.json").exists():
        return magnitudes, exposure
    digest = read(folder / "usage.json")["groups_sha256"]
    for f in sorted(folder.glob("*-norms.json")):
        record = read(f)
        if record["groups"] != digest:
            raise ValueError("feature group mismatch")
        for name, stats in record["stats"].items():
            magnitudes.append(
                dict(
                    model=record["source"],
                    step=record["step"],
                    tokens=record["tokens"],
                    group=name,
                    checkpoint=record["checkpoint"],
                    **stats,
                )
            )

    def add_rows(group_digest, model, reference, contrast, results):
        if group_digest != digest:
            raise ValueError("feature group mismatch")
        for domain, entries in results.items():
            for name, stats in entries.items():
                exposure.append(
                    dict(
                        model=model,
                        reference_model=reference,
                        contrast=contrast,
                        domain=domain,
                        group=name,
                        **stats,
                    )
                )

    for f in sorted(folder.glob("*-vs-*.json")):
        record = read(f)
        add_rows(
            record["groups_sha256"],
            record["candidate"],
            record["reference"],
            "trained models",
            record["results"],
        )
    for f in sorted((ROOT / "runs").glob("*-pathways/complete.json")):
        record = read(f)
        if "by_exposure" in record:
            model = record["source"]["source"]
            add_rows(
                record["exposure"]["groups"],
                model,
                model,
                "lookup disabled minus enabled",
                record["by_exposure"],
            )
    return sorted(magnitudes, key=lambda x: x["tokens"]), exposure


def last_equations():
    scores, changes = [], []
    for path in sorted((ROOT / "audit" / "arithmetic").glob("*-last-equation-online.json")):
        name = path.name.removesuffix("-last-equation-online.json")
        folder = ROOT / "runs" / (name + "-last-equation")
        run = read(folder / "run.json")
        card = read(folder / "complete.json")
        receipt = read(path)
        if (
            receipt["wandb"]["id"] != run["id"]
            or receipt["sha256"] != card["settings"]["model"]["sha256"]
            or receipt["outputs"] != card["outputs"]
            or receipt["original"] != card["settings"]["original"]
        ):
            raise ValueError("arithmetic diagnostic changed")
        for group, values in card["result"]["groups"].items():
            scores.append(dict(name=name, url=run["url"], group=group, **values))
        for effect, values in card["result"]["comparisons"].items():
            changes.append(dict(name=name, effect=effect, **values))
    return scores, changes


def science_support():
    records, paired = [], []
    folder = ROOT / "audit" / "evidence"
    for path in sorted(folder.glob("*-online.json")):
        item = read(path)
        if item["matched"] != len(item["metrics"]):
            raise ValueError("incomplete passage controls")
        records.append({k: item[k] for k in ("name", "url", "assignment", "matched")} | item["metrics"])
    known = {r["name"]: r["assignment"] for r in records}
    for path in sorted(folder.glob("*-paired.json")):
        item = read(path)
        reference, candidate = item["reference"], item["candidate"]
        if known[reference] != known[candidate]:
            raise ValueError("different passage comparisons")
        for effect, stats in item["results"].items():
            paired.append(
                dict(reference_model=reference, candidate_model=candidate, effect=effect, **stats)
            )
    return records, paired


def sampled_math():
    records = []
    for path in sorted((ROOT / "audit" / "rollouts").glob("*-online.json")):
        item = read(path)
        if item["matched"] != item["batches"]:
            raise ValueError("incomplete outcome sampling")
        for key, stats in item["by_source"].items():
            records.append(dict(run=item["name"], url=item["url"], parent=item["model"], pool=key, **stats))
    return records


def head_cache_records():
    from climb.fetch import digest

    rows = []
    for path in sorted((ROOT / "audit" / "heads").glob("heads-*.json")):
        record = read(path)
        folder = ROOT / "runs" / path.stem
        cfg = record["config"]
        run = read(folder / "run.json")
        if (
            record["matched"] != cfg["rounds"]
            or record["run"] != run["id"]
            or cfg != run["config"]
            or record["journal"] != digest(folder / "metrics.jsonl")
            or record["final"] != digest(folder / "complete.json")
            or record["summary"] != read(folder / "complete.json")["summary"]
        ):
            raise ValueError("changed cache benchmark")
        for key in ("grouped", "full"):
            if (
                cfg["parents"][key]["sha256"]
                != read(ROOT / "runs" / cfg[key] / "complete.json")["checkpoint_sha256"]
            ):
                raise ValueError("changed cache parent")
        rows.append(
            dict(
                name=path.stem,
                pair=cfg["pair"],
                grouped=cfg["grouped"],
                full=cfg["full"],
                batch=cfg["batch"],
                capacity=cfg["capacity"],
                prefix=cfg["prefix"],
                steps=cfg["steps"],
                rounds=cfg["rounds"],
                warmup=cfg["warmup"],
                positions=cfg["batch"] * cfg["steps"] * cfg["rounds"],
                subset=cfg["input_hashes"]["subset"],
                gpu=cfg["gpu"],
                dtype=cfg["dtype"],
                **{k.removeprefix("total/"): v for k, v in record["summary"].items()},
            )
        )
    return rows


def decode_records():
    records = []
    for path in sorted((ROOT / "audit" / "decode").glob("*-online.json")):
        item = read(path)
        cfg = item["config"]
        if item["matched"] != cfg["rounds"] or item["matched"] < 1:
            raise ValueError("incomplete decoding comparison")
        records.append(
            dict(
                run=item["name"],
                url=item["url"],
                model_sha256=cfg["parent"]["sha256"],
                subset_sha256=cfg["input_hashes"]["subset"],
                seed=cfg["seed"],
                gpu=cfg.get("gpu"),
                runtime=cfg.get("torch"),
                format=cfg.get("kv_format"),
                scaling=cfg.get("scale"),
                batch=cfg["batch"],
                capacity=cfg["capacity"],
                prefix=cfg["prefix"],
                warmup=cfg["warmup"],
                rounds=cfg["rounds"],
                steps=cfg["steps"],
                positions=cfg["rounds"] * cfg["steps"] * cfg["batch"],
                compared=cfg["rounds"] * cfg["batch"],
                **item["summary"],
            )
        )
    return sorted(records, key=lambda r: (r["capacity"], r["batch"], r["run"]))


def pooled_decode(records):
    """Reconstruct total seconds. Do not take the arithmetic mean of rates or speedups."""
    groups = {}
    fields = (
        "capacity",
        "batch",
        "prefix",
        "steps",
        "rounds",
        "warmup",
        "model_sha256",
        "gpu",
        "runtime",
        "format",
        "scaling",
    )
    for run in records:
        key = tuple(run[k] for k in fields)
        groups.setdefault(key, []).append(run)
    result = []
    for key, group in groups.items():
        if len(set(r["seed"] for r in group)) < len(group):
            # Repeated runs with identical seeds are useful as raw timings but are
            # not independent samples of input histories.
            continue
        positions = sum(r["positions"] for r in group)
        compared = sum(r["compared"] for r in group)
        row = dict(zip(fields, key, strict=True))
        row.update(
            runs=len(group),
            seeds=" ".join(str(r["seed"]) for r in group),
            positions=positions,
            compared=compared,
            blocks=sum(r["rounds"] for r in group),
        )
        for path in ("torch", "bf16", "fp8"):
            sec = sum(r["positions"] / r[path + "/aggregate_tps"] for r in group)
            row[path + "_tps"] = positions / sec
            sizes = {r[path + "/cache_mib"] for r in group}
            if len(sizes) != 1:
                raise ValueError("inconsistent cache storage")
            row[path + "_mib"] = sizes.pop()
        row["speedup"] = row["fp8_tps"] / row["bf16_tps"] - 1
        row["wins"] = sum(r["fp8_vs_bf16/faster_blocks"] for r in group)
        for metric in ("agreement", "mean_kl"):
            row[metric] = sum(r["compared"] * r["fp8_vs_bf16/" + metric] for r in group) / compared
        result.append(row)
    return sorted(result, key=lambda x: (x["capacity"], x["batch"]))


def replay_profile():
    """Read only the measured part of the verified compaction comparison."""
    import math
    import numpy as np
    from climb.fetch import digest

    result = []
    series = []
    for p in sorted((ROOT / "audit" / "compact").glob("*-online.json")):
        r = read(p)
        path = ROOT / "runs" / r["name"] / "metrics.jsonl"
        if digest(path) != r["metrics"] or r["matched"] != r["config"]["rounds"]:
            raise ValueError("unverified compaction comparison")
        cfg = r["config"]
        src = ROOT / "runs" / cfg["source"] / "actions.u16"
        if digest(src) != cfg["actions"]:
            raise ValueError("changed replay source")
        begin = cfg["warmup"]
        values = np.memmap(src, dtype="<u2", mode="r").reshape(-1, cfg["batch"], cfg["limit"])
        sizes = (values[begin : begin + cfg["rounds"]] != 65535).sum(-1)
        slot_total = 0
        for start in range(0, cfg["limit"], 16):
            useful = np.clip(sizes - start, 0, 16).sum(axis=1) / 16
            live = (sizes > start).sum(axis=1)
            active = np.where(live > 0, cfg["batch"], 0)
            width = np.where(live > 0, np.maximum(cfg["minimum"], 2 ** np.ceil(np.log2(live.clip(1)))), 0)
            slot_total += int(width.sum()) * 16
            series.append(
                dict(
                    name=r["name"],
                    start=start,
                    active=float(useful.mean()),
                    fixed=float(active.mean()),
                    shrink=float(width.mean()),
                )
            )
        if sizes.sum() != r["summary"]["total/tokens"] or not math.isclose(
            sizes.sum() / slot_total, r["summary"]["bf16_shrink/useful"]
        ):
            raise ValueError("activation counts changed")
        result.append(
            dict(name=r["name"], url=r["url"], source=cfg["source"], rounds=cfg["rounds"], **r["summary"])
        )
    return result, series


def prefix_schedule():
    """Only expose the two verified replays, together with their paired intervals."""
    path = ROOT / "audit" / "cooldown" / "prefix-cooldown-online.json"
    if not path.exists():
        return [], []
    from climb.fetch import digest

    info = read(path)
    first, last = info["start"], info["end"]
    end_stable = first + info["stable_updates"]
    if not first < end_stable < last:
        raise ValueError("invalid schedule change")
    series = []
    for role, run in zip(("control", "candidate"), info["runs"], strict=True):
        name = info[role]
        folder = ROOT / "runs" / name
        meta = read(folder / "run.json")
        if (
            meta["id"] != run["id"]
            or run["matched"] != last - first
            or digest(folder / "metrics.jsonl") != run["journal"]
            or digest(folder / "complete.json") != run["results"]
        ):
            raise ValueError("unverified schedule replay")
        rows = journal(folder)
        for step, r in enumerate(rows, first + 1):
            if step != r["progress/step"] or step * info["span"] != r["progress/tokens"]:
                raise ValueError("schedule cursor")
            series.append(
                dict(
                    name=name,
                    role=role,
                    step=step,
                    tokens=r["progress/tokens"],
                    lr=r["optim/lr"],
                    muon_lr=r["optim/muon_lr"],
                    loss=r["train/loss"],
                    labels=r["train/labels"],
                    seconds=r["profile/step_s"],
                    url=meta["url"],
                )
            )
    effects = [
        dict(
            domain=key,
            first=first + 1,
            stable_end=end_stable,
            last=last,
            control_minus_original=info["control_minus_original"][key],
            **info["effects"][key],
        )
        for key in DOMAINS
    ]
    return series, effects


def assemble():
    from climb.ledger import completed
    from climb.policy_stats import verified as policies
    from climb.math_changes import records as math_changes

    prefix_rates, prefix_effects = prefix_schedule()
    compaction, occupancy = replay_profile()
    final_models, final_tests = official_scores()
    repeat_scores, repeat_stages = repeat_records(final_tests)
    rate_pilots, rate_effects, rate_gradients = rate_study()
    confirmed, confirmation_effects = rate_confirmation()
    spikes, attributions = spike_rows()
    row_groups, row_traces = interleaved_rows()
    milestones, stability, transitions = science_timeline()
    arithmetic, arithmetic_effects = last_equations()
    support, support_effects = science_support()
    recipes = recipe_data()
    decode = decode_records()
    repeated, transfers = passages(recipes)
    directory = ROOT / "runs"
    experiments = []
    evaluations = []
    fits = []
    shifts = []
    pathways = []
    routing_weights = {}
    pair_norms, pair_exposure = pair_features()
    for folder in sorted(directory.iterdir()):
        if not (folder / "run.json").exists():
            continue
        if (folder / "training.json").exists() and (folder / "metrics.jsonl").exists():
            run = curve(folder)
            if run:
                experiments.append(run)
        elif (folder / "complete.json").exists():
            data = read(folder / "complete.json")
            if "metrics" in data and "shift/delta" in data["metrics"]:
                settings = read(folder / "run.json")
                shifts.append(
                    dict(
                        name=folder.name,
                        recipe=settings["config"]["recipe"],
                        snapshot=settings["config"]["model"]["source"],
                        cursor=settings["config"]["cursor"],
                        url=settings["url"],
                        **data["metrics"],
                    )
                )
            if folder.name.endswith("-pathways") and "modes" in data:
                if folder.name == "d01-attnres-73m-500m-pathways":
                    routing_weights = data["statistics"]
                for mode, entries in data["results"].items():
                    for domain, metrics in entries.items():
                        pathways.append(
                            dict(
                                name=folder.name,
                                source=data["source"]["source"],
                                url=read(folder / "run.json")["url"],
                                mode=mode,
                                domain=domain,
                                **metrics,
                            )
                        )
            if "checkpoint_sha256" in data and "source" in data and "train/loss" in data:
                settings = read(folder / "run.json")
                config = settings["config"]
                rows = journal(folder)
                fits.append(
                    dict(
                        name=folder.name,
                        url=settings["url"],
                        source=data["source"]["source"],
                        method=config["method"],
                        lr=config["lr"],
                        pools=config["pools"],
                        epochs=config["epochs"],
                        parameters=config["parameters"],
                        steps=data["progress/step"],
                        positions=data["progress/tokens"],
                        examples=sum(r["train/batch_examples"] for r in rows),
                        allocated_gib=max(r["speed/peak_allocated_gib"] for r in rows),
                        train_seconds=sum(r["speed/step_s"] for r in rows),
                        labels=data["progress/labels"],
                        retain_kl=config.get("retain_kl", 0),
                        loss_kernel=config.get("loss_kernel", False),
                        route_kernel=config.get("route_kernel", False),
                        flat_fit=config.get("flat_fit", False),
                        replay_graph=config.get("replay_graph", False),
                        kl_graph_steps=sum(r.get("runtime/kl_graph", 0) for r in rows),
                        replay_positions=data.get("progress/replay_positions", 0),
                        replay_targets=data.get("progress/replay_targets", 0),
                        checkpoint=data["checkpoint_sha256"],
                    )
                )
            if "evaluator" in data:
                evaluations.append(
                    dict(
                        name=folder.name,
                        suite=data["suite"],
                        metrics=data["metrics"],
                        url=read(folder / "run.json")["url"],
                    )
                )
    ref = journal(directory / "ref-si1-v1.1.0")[-1]
    reference = {d: ref[f"val/{d}_loss"] for d in DOMAINS}
    benches = []
    for key in ("bench08", "bench16", "bench08g", "bench16g"):
        folder = directory / key
        if not (folder / "complete.json").exists():
            continue
        b = read(folder / "complete.json")
        benches.append(
            dict(
                micro=b["micro"],
                accumulated=b["accumulation"],
                captured=b.get("graph_muon", False),
                tps=b["result/aggregate_tps"],
                gib=b["profile/peak_gib"],
                steps=b["measure"],
                url=read(folder / "run.json")["url"],
            )
        )
    sample = ROOT / "audit" / "baseline-500000000-1337" / "sampling.json"
    shares = []
    if sample.exists():
        for source, values in read(sample)["sources"].items():
            shares.append(dict(source=SOURCES.get(source, source), key=source, **values))
        shares.sort(key=lambda s: -abs(s["observed"] - s["target"]))
    cooldown = []
    for name in ("bench16cool", "bench16dynamic"):
        bench = directory / name
        if (bench / "complete.json").exists():
            d = read(bench / "complete.json")
            cooldown.append(
                dict(
                    name=name,
                    url=read(bench / "run.json")["url"],
                    tps=d["result/aggregate_tps"],
                    gib=d["profile/peak_gib"],
                    steps=d["measure"],
                    step=d["step"],
                )
            )
    permutation = ROOT / "audit" / "baseline-shuffled-500000000-1337" / "visibility.json"
    audit = read(permutation) if permutation.exists() else {}
    for exp in experiments:
        if exp["name"] in ("a01-si1-73m-500m", "f01-shuffled-73m-500m") and audit:
            key = "original" if exp["recipe"] == "baseline" else "shuffled"
            if exp["data_hash"] != audit[key]:
                raise ValueError("order comparison used a different stream")
    devices = []
    for exp in [*experiments, *fits]:
        receipt = ROOT / "audit" / "runs" / (exp["name"] + "-online.json")
        if receipt.exists():
            audited = read(receipt)
            stats = audited["wandb"].get("device")
            if stats and audited["wandb"]["url"] == exp["url"]:
                devices.append(dict(name=exp["name"], **stats))
    ledger = completed(ROOT)
    effects = pair_records()
    seeds = data_seed_pairs()
    explanations, solution_effects = explanation_records()
    trace_checks, trace_changes = trace_records()
    ranking, ranking_effects = ranking_records()
    numerals, numeral_effects = numeral_records()
    time_trade, time_trade_effects = time_trade_records()
    return dict(
        generated=datetime.now(timezone.utc).isoformat(),
        devices=devices,
        ledger=ledger,
        effort=effort(ledger),
        math_changes=math_changes(ROOT, effects),
        interventions=intervention_table(effects, seeds, ledger),
        science_retention=science_retention(fits, effects, ledger),
        compaction=compaction,
        occupancy=occupancy,
        seed_pairs=seeds,
        repeat_effects=repeat_effects(effects, seeds, ledger),
        explanations=explanations,
        solution_effects=solution_effects,
        ranking=ranking,
        ranking_effects=ranking_effects,
        visits=visit_records(),
        fit_rates=lesson_records("fit_rates"),
        trace_checks=trace_checks,
        trace_changes=trace_changes,
        arithmetic_ladder=lesson_records("arithmetic_ladder"),
        time_trade=time_trade,
        time_trade_effects=time_trade_effects,
        practice_budget=lesson_records("practice_budget"),
        lessons=lesson_records("lessons"),
        arithmetic_retention=arithmetic_retention_records(),
        numerals=numerals,
        numeral_effects=numeral_effects,
        fractions=fraction_records(),
        confirmed=confirmed,
        confirmation_effects=confirmation_effects,
        spikes=spikes,
        attributions=attributions,
        row_groups=row_groups,
        row_traces=row_traces,
        milestones=milestones,
        continuation_loss=continuation_loss(milestones),
        stability=stability,
        transitions=transitions,
        rate_pilots=rate_pilots,
        rate_effects=rate_effects,
        rate_gradients=rate_gradients,
        last_equations=arithmetic,
        last_equation_effects=arithmetic_effects,
        replays=microbatch_replays(),
        profiles=verified_profiles(),
        fit_profiles=verified_profiles("fit_profiles"),
        recipes=recipes,
        plan_10b=ten_billion_plan(recipes),
        repetition=repeated,
        earlier_passages=earlier_passages(),
        specialists=specialist_records(),
        final_models=final_models,
        final_tests=final_tests,
        repeat_scores=repeat_scores,
        repeat_stages=repeat_stages,
        cross_source=transfers,
        experiments=experiments,
        effects=effects,
        near_questions=near_questions(),
        fits=fits,
        reading=reading_records(),
        joint=[row for file in sorted((ROOT / "audit" / "joint").glob("*.json")) for row in read(file)],
        evidence=support,
        evidence_effects=support_effects,
        rollouts=sampled_math(),
        policies=policies(),
        decode=decode,
        pooled_decode=pooled_decode(decode),
        head_cache=head_cache_records(),
        shifts=shifts,
        pathways=pathways,
        routing_weights=routing_weights,
        visibility=audit.get("visibility", []),
        order_sources=audit.get("sources", []),
        pair_norms=pair_norms,
        pair_exposure=pair_exposure,
        cooldown=cooldown,
        prefix_rates=prefix_rates,
        prefix_effects=prefix_effects,
        reference=reference,
        benches=benches,
        shares=shares,
        evaluations=evaluations,
    )


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    folder = out / "data"
    folder.mkdir(exist_ok=True)
    data = assemble()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    (folder / "progress.json").write_text(payload + "\n")
    csv_file(
        folder / "validation.csv",
        [dict(name=r["name"], **v) for r in data["experiments"] for v in r["val"]],
    )
    csv_file(
        folder / "pretraining.csv",
        [{k: v for k, v in run.items() if k not in ("train", "val")} for run in data["experiments"]],
    )
    for key in (
        "effects",
        "near_questions",
        "fits",
        "joint",
        "reading",
        "evidence",
        "evidence_effects",
        "rollouts",
        "policies",
        "decode",
        "pooled_decode",
        "head_cache",
        "shifts",
        "pathways",
        "visibility",
        "order_sources",
        "pair_norms",
        "pair_exposure",
        "cooldown",
        "prefix_rates",
        "prefix_effects",
        "devices",
        "ledger",
        "effort",
        "math_changes",
        "compaction",
        "occupancy",
        "seed_pairs",
        "repeat_effects",
        "explanations",
        "solution_effects",
        "ranking",
        "ranking_effects",
        "visits",
        "arithmetic_ladder",
        "fit_rates",
        "trace_checks",
        "trace_changes",
        "time_trade",
        "time_trade_effects",
        "practice_budget",
        "arithmetic_retention",
        "numerals",
        "numeral_effects",
        "fractions",
        "lessons",
        "interventions",
        "science_retention",
        "confirmed",
        "confirmation_effects",
        "spikes",
        "attributions",
        "row_groups",
        "row_traces",
        "milestones",
        "continuation_loss",
        "stability",
        "transitions",
        "rate_pilots",
        "rate_effects",
        "rate_gradients",
        "last_equations",
        "last_equation_effects",
        "recipes",
        "plan_10b",
        "repetition",
        "earlier_passages",
        "specialists",
        "final_models",
        "final_tests",
        "repeat_scores",
        "repeat_stages",
        "cross_source",
        "replays",
        "profiles",
        "fit_profiles",
    ):
        csv_file(folder / (key + ".csv"), data[key])
    csv_file(folder / "gpu.csv", data["benches"])
    csv_file(folder / "sampling.csv", data["shares"])
    csv_file(
        folder / "evaluations.csv",
        [dict(name=e["name"], suite=e["suite"], **e["metrics"]) for e in data["evaluations"]],
    )
    template = Path(__file__).with_name("dashboard.html").read_text()
    rendered = template.replace("/*RECORDS*/null", payload)
    temp = out / "progress.partial"
    temp.write_text(rendered, encoding="utf-8")
    temp.replace(out / "progress.html")
    print(out / "progress.html", len(data["experiments"]), "pretraining runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)
