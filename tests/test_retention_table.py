"""Do not mix up the directions, units or parents of the two score changes."""

from xml.etree import ElementTree as ET

import pytest

from climb.figures import retention_chart
from climb.report import science_retention


def inputs():
    fits, effects, ledger = [], [], []
    for parent, names in (
        ("released", ("r01-science", "r02-science")),
        ("h01-mix-73m-2500m", ("h01-science", "h01-science-retain")),
    ):
        for held, name in enumerate(names):
            fits.append(
                dict(
                    name=name,
                    checkpoint=name,
                    source=parent,
                    method="science",
                    lr=0.00002,
                    pools="same",
                    epochs=1,
                    parameters=1000,
                    steps=729,
                    positions=7735341,
                    examples=27183,
                    labels=438159,
                    route_kernel=False,
                    train_seconds=125 + 100 * held,
                    replay_positions=729 * 2048 * held,
                    replay_targets=729 * 256 * held,
                    retain_kl=2 * held,
                )
            )
            ledger.append(dict(name=name, checkpoint=name, status="matched"))
            for measure, metric, delta, base in (
                ("text", "mean", 0.12 - 0.10 * held, 2.7),
                ("dev", "science", 0.08 - 0.01 * held, 0.49),
            ):
                suffix = "-dev" if measure == "dev" else ""
                effects.append(
                    dict(
                        reference=parent + suffix,
                        candidate=name + suffix,
                        measure=measure,
                        metric=metric,
                        clean=False,
                        base=base,
                        value=base + delta,
                        delta=delta,
                        low=delta - 0.01,
                        high=delta + 0.01,
                    )
                )
    return fits, effects, ledger


def test_retention_table_needs_complete_verified_pairs(tmp_path):
    fits, effects, ledger = inputs()
    assert not science_retention(fits, effects, ledger[1:3])
    assert len(science_retention(fits, effects[:-1], ledger)) == 2
    points = science_retention(fits, effects + [dict(effects[0], clean=True, delta=2)], ledger)
    assert [p["science_pp_delta"] for p in points] == pytest.approx([8, 7] * 2)
    assert [p["text_delta"] for p in points] == pytest.approx([0.12, 0.02] * 2)
    retention_chart({"science_retention": points[:2]}, tmp_path)
    assert not (tmp_path / "retention.svg").exists()
    retention_chart({"science_retention": points}, tmp_path)
    assert len(ET.parse(tmp_path / "retention.svg").findall(".//{*}circle")) == 8


def test_retention_rejects_different_tasks_or_training_budgets():
    fits, effects, ledger = inputs()
    for key in ("lr", "replay_targets", "replay_positions", "labels", "steps", "retain_kl"):
        broken = [*fits[:-1], dict(fits[-1], **{key: 0})]
        with pytest.raises(ValueError):
            science_retention(broken, effects, ledger)
    effects[-1]["base"] = 0.45
    with pytest.raises(ValueError, match="parent"):
        science_retention(fits, effects, ledger)
