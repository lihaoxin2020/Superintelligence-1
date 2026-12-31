from xml.etree import ElementTree as ET

import pytest

from climb.figures import practice_chart, solution_chart, visit_chart


def test_short_answers_plot_uses_all_four_cells_on_both_parents(tmp_path):
    rows = [
        dict(parent=p, task=t, effect=k, delta=d, low=d - 0.032, high=d + 0.032, clean=False)
        for p in ("released", "h01-mix-73m-2500m")
        for t in ("gsm8k-dev", "openmath-proxy")
        for k, d in zip(
            ("originals", "rewrites", "both", "interaction"), (-0.08, 0, 0.09, 0.01), strict=True
        )
    ]
    path = tmp_path / "solutions.svg"
    solution_chart({"solution_effects": rows[:8]}, tmp_path)
    assert not path.exists()
    solution_chart({"solution_effects": rows + [dict(rows[0], clean=True, delta=1)]}, tmp_path)
    text = path.read_text()
    assert "-8.0" in text and "+9.0" in text and "+100.0" not in text
    assert len(ET.parse(path).findall(".//{*}circle")) == 12


def test_signal_chart_only_reports_observed_arms(tmp_path):
    path = tmp_path / "visits.svg"
    points = [
        dict(
            draws=d,
            passes=e,
            questions=131072 // (d * e),
            share_contributing=0.324,
            ever_mixed=7654,
            gsm=0.25,
            proxy=0.28,
        )
        for d, e in ((2, 4), (4, 2), (8, 1), (4, 1))
    ]
    visit_chart({"visits": points[:3]}, tmp_path)
    assert not path.exists()
    visit_chart({"visits": points}, tmp_path)
    content = [node.text for node in ET.parse(path).findall(".//{*}text")]
    for item in ("32.4%", "7,654", "128", "287"):
        assert content.count(item) == 4


def test_practice_chart_uses_matched_rates_and_all_initializations(tmp_path):
    from climb.arithmetic_ladder import PARENTS, H

    rows = [
        dict(name=k, source=p, gsm=0.875 if k == "r-practice-low" else 0.239, proxy=0.367)
        for k, p in {**PARENTS, "h-tiny-plain": H}.items()
    ]
    evaluations = [
        dict(name="released-math-dev", metrics={"gsm8k-dev/pass1": 0.3}),
        dict(name="released-math-proxy", metrics={"openmath-proxy/pass1": 0.25}),
    ]
    practice_chart({"arithmetic_ladder": rows, "evaluations": evaluations}, tmp_path)
    path = tmp_path / "practice.svg"
    svg = path.read_text()
    assert "87.5%" not in svg and svg.count("23.9%") == 8 and svg.count("36.7%") == 8
    assert len(ET.parse(path).findall(".//{*}circle")) == 16
    with pytest.raises(ValueError, match="missing"):
        practice_chart({"arithmetic_ladder": rows[:-1], "evaluations": evaluations}, tmp_path)


def test_practice_budget_uses_time_and_shared_fraction_scale(tmp_path):
    from climb.figures import budget_chart

    inputs = [
        dict(name=name, inputs=2_000_000 * i, labels=830_000 * i, seconds=91 * i, gsm=i / 8, proxy=i / 16)
        for i, name in enumerate(("h-math-common", "h-math-repeats", "h-tiny-plain"), 1)
    ]
    budget_chart({"practice_budget": inputs}, tmp_path)
    source = (tmp_path / "budget.svg").read_text()
    assert "4.00M and 6.00M" in source and "1.66M and 2.49M" in source
    assert "zero to 300 seconds" in source and "zero to 40%" in source
    assert source.count(">192</text>") == 2
    with pytest.raises(ValueError, match="arms"):
        budget_chart({"practice_budget": inputs[::-1]}, tmp_path)


def test_reading_penalties_use_the_starting_model_and_common_budget(tmp_path):
    import math

    from climb.figures import penalty_chart

    rows = [
        dict(
            size="expanded",
            parent="base",
            kl=weight,
            examples=1200,
            text_change=math.log(1 + 0.1 * i),
            gsm=0.25,
            proxy=0.125,
            science=0.48,
            science_change=-0.02,
        )
        for i, weight in enumerate([0, 0.5, 0.05, 0.005])
    ]
    data = {
        "arithmetic_retention": rows[:2],
        "evaluations": [
            {"name": "base-dev", "metrics": {"science/score": 0.50}},
            {"name": "base-math-dev", "metrics": {"gsm8k-dev/pass1": 0.0625}},
            {"name": "base-math-proxy", "metrics": {"openmath-proxy/pass1": 0.125}},
        ],
    }
    path = tmp_path / "penalties.svg"
    penalty_chart(data, tmp_path)
    assert not path.exists()
    data["arithmetic_retention"] = rows + [dict(rows[0], size="initial")]
    penalty_chart(data, tmp_path)
    content = [node.text for node in ET.parse(path).findall(".//{*}text")]
    assert content.count("128") == 9 and content.count("1.000×") == 2 and content.count("50.0%") == 1
    assert content.index("1.300×") < content.index("1.100×")
    rows[0]["science_change"] = 0.2
    with pytest.raises(ValueError, match="starting"):
        penalty_chart(data, tmp_path)


def test_order_plot_keeps_whole_stage_totals_and_predecessors(tmp_path):
    from climb.figures import lesson_chart

    rows = [
        dict(name=k, parent=p, gsm=g / 512, proxy=o / 1024, seconds=s)
        for k, p, g, o, s in (
            ("start", "base", 180, 312, 1400),
            ("h-full-first", "base", 50, 100, 160),
            ("h-full-last", "start", 75, 225, 165),
            ("h-short-last", "start", 121, 252, 142),
            ("h-practice-last", "h-full-first", 191, 368, 1401),
        )
    ]
    path = tmp_path / "lessons.svg"
    lesson_chart({"lessons": rows}, tmp_path)
    labels = [v.text for v in ET.parse(path).findall(".//{*}text")]
    assert "180 → 75" in labels and "100 → 368" in labels
    assert "-105" in labels and "+268" in labels
    rows[4]["parent"] = "start"
    with pytest.raises(ValueError, match="lesson order"):
        lesson_chart({"lessons": rows}, tmp_path)
