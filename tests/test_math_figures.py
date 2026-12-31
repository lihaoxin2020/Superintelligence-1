from xml.etree import ElementTree as ET

from climb.figures import solution_chart, visit_chart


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
