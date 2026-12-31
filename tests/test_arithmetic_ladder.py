import json

import pytest

from climb import arithmetic_ladder as ladder, report
from climb.lessons import FIELDS


def test_trace_preference_uses_openmath_first_and_gsm_to_break_tie():
    plain, named = ladder.STYLES
    a = dict(gsm=0.25, proxy=0.30)
    b = dict(gsm=0.30, proxy=0.29)
    assert ladder.choose_style({plain: a, named: b}) == plain
    assert ladder.choose_style({plain: a, named: dict(b, proxy=0.30)}) == named
    with pytest.raises(ValueError, match="both styles"):
        ladder.choose_style({plain: a})


def test_equal_math_lesson_checks_schedule_and_exact_data_despite_different_base():
    high = dict(
        initial={"source": "long"},
        steps=2,
        order_sha256="x",
        lr=0.0002,
        route_kernel=True,
        parameters=72945683,
        datasets={"arithmetic": "id1"},
    )
    low = dict(high, initial={"source": "other"}, parameters=72903699, lr=0.00005)
    del low["route_kernel"]
    steps = [{k: i for k in FIELDS} for i in (1, 2)]
    reduced = [dict(r, **{"optim/lr": r["optim/lr"] / 4}) for r in steps]
    ladder.check_equal(high, low, steps, reduced, lower=True)
    ladder.check_equal(high, dict(low, lr=0.0002), steps, steps)
    for field in FIELDS:
        bad = [reduced[0], dict(reduced[1], **{field: 0})]
        with pytest.raises(ValueError, match="schedule"):
            ladder.check_equal(high, low, steps, bad, lower=True)
    with pytest.raises(ValueError, match="peak rate"):
        ladder.check_equal(high, low, steps, reduced)
    with pytest.raises(ValueError, match="settings"):
        ladder.check_equal(high, dict(low, datasets={"arithmetic": "id2"}), steps, reduced, lower=True)
    with pytest.raises(ValueError, match="settings"):
        ladder.check_equal(high, dict(low, order_sha256="y"), steps, reduced, lower=True)


@pytest.mark.parametrize(("study", "n"), [("arithmetic_ladder", 9), ("lessons", 5)])
def test_report_checks_identity_and_cardinality(tmp_path, monkeypatch, study, n):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.lesson_records(study) == []
    folder = tmp_path / "audit"
    folder.mkdir()
    dest = folder / (study + ".json")
    rows = []
    for i in range(n):
        path = tmp_path / "runs" / str(i)
        path.mkdir(parents=True)
        rows.append(
            dict(
                name=str(i),
                parent="parent",
                sha256=f"sha{i}",
                source_sha256="base",
                order="x",
                inputs=8,
                labels=3,
                examples=1,
                steps=1,
            )
        )
        (path / "complete.json").write_text(
            json.dumps(dict(checkpoint_sha256=f"sha{i}", source=dict(source="parent", sha256="base")))
        )

    def save(items):
        dest.write_text(
            json.dumps(items if study == "arithmetic_ladder" else dict(practice="0", models=items))
        )

    save(rows)
    assert report.lesson_records(study) == rows
    save(rows[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        report.lesson_records(study)
    save([dict(rows[0], parent="other"), *rows[1:]])
    with pytest.raises(ValueError, match="changed"):
        report.lesson_records(study)
    if study == "arithmetic_ladder":
        save([dict(rows[0], order="other"), *rows[1:]])
        with pytest.raises(ValueError, match="unmatched"):
            report.lesson_records(study)
    else:
        save(rows[::-1])
        with pytest.raises(ValueError, match="first lesson"):
            report.lesson_records(study)
