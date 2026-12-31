"""Each chart row requires two verified and matched pairs at the same training budget."""

from math import expm1
from xml.etree import ElementTree as ET

import pytest

from climb.figures import repeat_chart
from climb.repeat_effects import MODELS, summarize


def example(a="b", b="rates"):
    ledger = []
    effects = []
    for i, seed in enumerate((1337, 7331)):
        names = [MODELS[k][i] for k in (a, b)]
        for name in names:
            ledger.append(
                dict(name=name, seed=seed, tokens=500_000_000, method="pretrain", status="matched")
            )
        for measure, metric, steps in (("text", "mean", (-0.1, 0.02)), ("dev", "science", (0.06, -0.02))):
            suffix = "-dev" if measure == "dev" else ""
            effects.append(
                dict(
                    reference=names[0] + suffix,
                    candidate=names[1] + suffix,
                    measure=measure,
                    metric=metric,
                    clean=False,
                    delta=steps[i],
                )
            )
    stats = [
        dict(
            reference_arm=a,
            candidate_arm=b,
            metric=metric,
            delta=d,
            low=d - 0.01,
            high=d + 0.01,
            resamples=10000,
        )
        for metric, d in (("mean", -0.04), ("science", 0.02))
    ]
    return effects, stats, ledger


def test_two_initializations_are_separate(tmp_path):
    effects, stats, ledger = example()
    assert not summarize(effects[:2], [], ledger[:2])
    rows = summarize(effects + [{**effects[0], "clean": True, "delta": 0.22}], stats, ledger)
    (r,) = rows
    assert r["first_reference"] == "b01-token-73m-500m"
    assert r["second_candidate"] == "g11-rates-73m-500m"
    assert r["first_science_pp"] == 6 and r["second_science_pp"] == -2
    assert r["second_ppl_drop_pct"] == pytest.approx(-100 * expm1(0.02))
    assert r["ppl_drop_pct"] == pytest.approx(-100 * expm1(-0.04))
    assert r["ppl_low"] == pytest.approx(-100 * expm1(-0.03))
    assert r["ppl_high"] == pytest.approx(-100 * expm1(-0.05))
    repeat_chart({"repeat_effects": rows}, tmp_path)
    root = ET.parse(tmp_path / "repeat.svg")
    # One marker of each type per header and per data cell on each axis.
    assert len(root.findall(".//{*}circle")) == len(root.findall(".//{*}polygon")) == 4
    assert {"+9.52%", "-2.02%", "+6.00", "-2.00"} <= {t.text for t in root.findall(".//{*}text")}


def test_no_stale_or_unverified_pooled_results():
    effects, stats, ledger = example("extended", "fullkv")
    for k, value in [("tokens", 125_000_000), ("seed", 1337), ("status", "pending")]:
        with pytest.raises(ValueError):
            summarize(effects, stats, [*ledger[:-1], {**ledger[-1], k: value}])
    with pytest.raises(ValueError):
        summarize(effects[:-1], stats, ledger)
    with pytest.raises(ValueError):
        summarize([{**effects[0], "delta": 0.3}, *effects[1:]], stats, ledger)
    with pytest.raises(ValueError):
        summarize(effects, [{**stats[0], "first_seed": 0.02, "second_seed": -0.1}, stats[1]], ledger)
    with pytest.raises(ValueError):
        summarize(effects, [stats[1]], ledger)
    with pytest.raises(ValueError):
        summarize([*effects, effects[0]], stats, ledger)
