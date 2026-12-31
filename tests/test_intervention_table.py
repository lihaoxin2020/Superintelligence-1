"""The two axes use different units and opposite signs for a gain."""

import math
from xml.etree import ElementTree as ET

import pytest

from climb.figures import intervention_chart
from climb.report import intervention_table


def records():
    jobs = []
    effects = []
    for seed in [1, 2]:
        for code in ["a", "b"]:
            jobs.append(
                dict(
                    name=f"{code}0{seed}-pilot",
                    method="pretrain",
                    tokens=500_000_000,
                    status="matched",
                    seed=seed,
                )
            )
        for metric, d in [("mean", -0.1), ("science", 0.02)]:
            science = metric == "science"
            suffix = "-dev" if science else ""
            effects.append(
                dict(
                    reference=jobs[-2]["name"] + suffix,
                    candidate=jobs[-1]["name"] + suffix,
                    metric=metric,
                    measure="dev" if science else "text",
                    delta=d,
                    clean=False,
                    low=d - 0.03,
                    high=d + 0.03,
                )
            )
    pooled = [
        dict(
            reference_arm="a",
            candidate_arm="b",
            metric=r["metric"],
            delta=r["delta"],
            low=r["low"],
            high=r["high"],
        )
        for r in effects[:2]
    ]
    return effects, pooled, jobs


def test_interventions_only_verified_full_pairs(tmp_path):
    effects, pooled, jobs = records()
    assert not intervention_table(effects, [], jobs)
    assert not intervention_table(effects[:-1], pooled, jobs)
    assert not intervention_table(effects, pooled, jobs[:-1])
    rows = intervention_table(effects + [{**effects[0], "clean": True, "delta": 0.5}], pooled, jobs)
    assert len(rows) == 1
    r = rows[0]
    assert r["seeds"] == 2 and r["science_change_pp"] == 2
    assert r["science_low"] < 0 < r["science_high"]
    assert r["perplexity_drop_pct"] == pytest.approx(100 * (1 - math.exp(-0.1)))
    assert r["perplexity_low"] == pytest.approx(100 * (1 - math.exp(-0.07)))
    assert r["perplexity_low"] < r["perplexity_drop_pct"] < r["perplexity_high"]
    intervention_chart({"interventions": rows}, tmp_path)
    assert len(ET.parse(tmp_path / "changes.svg").findall(".//{*}circle")) == 2


def test_pooled_pair_cannot_change_seeds_or_estimate():
    effects, pooled, jobs = records()
    with pytest.raises(ValueError, match="seeds"):
        intervention_table(effects, pooled, [*jobs[:-1], {**jobs[-1], "seed": 17}])
    with pytest.raises(ValueError, match="pair estimate"):
        intervention_table(effects, [pooled[0], {**pooled[1], "delta": 0.3}], jobs)
