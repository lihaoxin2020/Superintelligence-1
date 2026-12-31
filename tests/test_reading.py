import math

import pytest

from climb import reading, report
from climb.runtime import write_json


def test_math_checkpoint_uses_only_admissible_text_losses():
    fits = [
        dict(name="zero", kl=0, proxy=0.38, gsm=0.26, text=3.4, text_change=1.1),
        dict(name="small", kl=0.005, proxy=0.37, gsm=0.29, text=2.349, text_change=0.049),
        dict(
            name="medium",
            kl=0.05,
            proxy=0.34,
            gsm=0.33,
            text=2.3 + math.log(1.05),
            text_change=math.log(1.05),
        ),
        dict(name="large", kl=0.5, proxy=0.34, gsm=0.32, text=2.31, text_change=0.01),
    ]
    assert reading.branch(fits)["name"] == "medium"
    fits[-1]["gsm"] = 0.33
    assert reading.branch(fits)["name"] == "large"
    with pytest.raises(ValueError, match="all four"):
        reading.branch(fits[:3])
    with pytest.raises(ValueError, match="no arithmetic"):
        reading.branch([dict(r, text_change=0.05) for r in fits])


def setup_points():
    rows = [
        dict(
            name="alt-" + str(i),
            base="base",
            parameters=29,
            science_source="sci",
            math_source="worked",
            original_science=0.55,
            original_gsm=0.35,
            original_proxy=0.32,
            gsm=0.33,
            sha256="digest-" + str(i),
            weight=w,
            science=s,
            proxy=p,
            text=2 + delta,
            text_delta=delta,
        )
        for i, (w, s, p, delta) in enumerate(
            [(0.25, 0.49, 0.33, 0.01), (0.5, 0.52, 0.31, 0.03), (0.75, 0.56, 0.32, 0.05)]
        )
    ]
    info = dict(names=[r["name"] for r in rows], base="base", science="sci", math="worked", kl=0.05)
    return rows, info


def test_combination_uses_the_same_rule_inside_the_limit():
    rows, info = setup_points()
    assert [r["chosen"] for r in reading.select(rows, info)] == [False, True, False]
    assert [r["chosen"] for r in reading.joint.choose(rows)] == [False, False, True]
    assert not any(
        r["chosen"] for r in reading.select([dict(r, text_delta=0.06, text=2.06) for r in rows], info)
    )
    with pytest.raises(ValueError, match="branches differ"):
        reading.select(rows, dict(info, science="sci2"))
    with pytest.raises(ValueError, match="unexpected combinations"):
        reading.select(rows[:-1], info)
    with pytest.raises(ValueError, match="nonfinite"):
        reading.select([dict(r, text_delta=math.nan) for r in rows], info)


def test_reading_report_detects_a_changed_winner(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.reading_records() == []
    rows, info = setup_points()
    monkeypatch.setattr(reading, "plan", lambda: info)
    chosen = reading.select(rows, info)
    dest = tmp_path / "audit" / "reading-comparison.json"
    dest.parent.mkdir()
    for row in rows:
        path = tmp_path / "runs" / row["name"] / "complete.json"
        path.parent.mkdir(parents=True)
        write_json(path, dict(checkpoint_sha256=row["sha256"]))
    payload = dict(rows=chosen, limit=0.05, plan=info)
    write_json(dest, payload)
    assert report.reading_records() == chosen
    chosen[-1]["chosen"] = True
    write_json(dest, payload)
    with pytest.raises(ValueError, match="decision changed"):
        report.reading_records()


def test_plan_separates_the_extra_checkpoint_names_from_the_frozen_roles(tmp_path, monkeypatch):
    from climb.fetch import digest

    audit = tmp_path / "audit"
    (audit / "joint").mkdir(parents=True)
    penalties = audit / "lessons.json"
    ticket = audit / "selection.json"
    decision = audit / "finalists.json"
    monkeypatch.setattr(reading, "AUDIT", audit)
    monkeypatch.setattr(reading, "PENALTIES", penalties)
    monkeypatch.setattr(reading.selection, "LOCAL", ticket)
    monkeypatch.setattr(reading.finalists, "DEST", decision)
    combos = audit / "joint" / (reading.H + ".json")
    write_json(combos, [dict(name="usual" + str(i)) for i in range(3)])

    def store_primary(ordinary):
        context = dict(
            base=reading.H,
            shortlist="set",
            joint=digest(combos),
            combined=dict(science_source="s", math_source=ordinary),
        )
        write_json(decision, dict(scratch=[context], roles={"choices": {"scratch": "main"}}))

    def save_ticket(names):
        write_json(ticket, dict(roles={"choices": {"scratch": "main"}}, models={n: {} for n in names}))

    write_json(
        penalties,
        [
            dict(
                name=str(k),
                size="expanded",
                parent=reading.H,
                kl=k,
                gsm=0.2,
                proxy=0.1,
                text_change=0.01 if k == 0.5 else 0.2,
                text=2.4,
            )
            for k in (0, 0.005, 0.05, 0.5)
        ],
    )
    save_ticket(["main"])
    store_primary("ordinary")
    info = reading.plan()
    assert info["math"] == "0.5" and info["science"] == "s" and not info["reuse"]
    save_ticket(["main", info["names"][0]])
    with pytest.raises(ValueError, match="extra blends"):
        reading.plan()
    save_ticket(["main"])
    store_primary("0.5")
    assert reading.plan()["reuse"] and reading.plan()["names"] == ["usual0", "usual1", "usual2"]
