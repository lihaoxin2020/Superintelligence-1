import pytest

from climb import finalists as f


def entry(name, science, proxy, gsm=0.16, text=2.7):
    return dict(
        base=name,
        combined=dict(name=name + "-joint", science=science, gsm=gsm, proxy=proxy, text=text),
        math=dict(name=name + "-math", gsm=gsm, proxy=proxy, text=text),
        science=dict(name=name + "-science", science=science, text=text),
    )


def test_science_tolerance_is_for_blends_only():
    a = entry("a", 0.57, 0.2)
    b = entry("b", 0.56, 0.24)
    assert f.pick([a, b]) == dict(combined="b-joint", science="a-science", math="b-math")
    b["combined"]["science"] -= 0.0001
    assert f.pick([b, a]) == dict(combined="a-joint", science="a-science", math="b-math")
    with pytest.raises(ValueError, match="distinct"):
        f.pick([a, a])


def test_development_ties():
    a = entry("a", 0.57, 0.2, gsm=0.17)
    b = entry("b", 0.57, 0.2, text=2.6)
    assert f.pick([a, b]) == dict(combined="a-joint", science="b-science", math="a-math")
    a["combined"]["gsm"] = 0.16
    assert f.pick([a, b])["combined"] == "b-joint"


def test_shared_challengers_and_independent_diagnostics():
    a = f.pick([entry("x", 0.5, 0.23)])
    b = f.pick([entry("y", 0.55, 0.24)])
    pairs = f.roles(a, b)
    assert pairs["choices"]["scratch_science"] == "x-science"
    assert "scratch_science" not in pairs["math"]
    assert pairs["math"]["derivative_science"] == "y-science"
    diagnostic = {k: {**r, "control": "another"} for k, r in pairs.items()}
    f.confirm(pairs, diagnostic)
    diagnostic["math"]["scratch"] = "x-math"
    with pytest.raises(ValueError, match="math scratch"):
        f.confirm(pairs, diagnostic)


def test_rejects_stale_or_mismatched_specialists(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "AUDIT", tmp_path)
    for subdir in ("shortlist", "joint"):
        (tmp_path / subdir).mkdir()
    evidence = dict(
        selection=dict(top_science="s", science="t", math="m"),
        rows=[dict(name=k) for k in ("s", "t", "m")],
    )
    f.write_json(tmp_path / "shortlist" / "a.json", evidence)
    row = dict(base="a", name="chosen", science_source="t", math_source="m", chosen=True)
    monkeypatch.setattr(f.shortlist, "study", lambda p: evidence)
    monkeypatch.setattr(f.joint, "read_model", lambda n: row)
    monkeypatch.setattr(f.joint, "choose", lambda rows: rows)
    f.write_json(tmp_path / "joint" / "a.json", [row])
    assert f.family("a")["science"]["name"] == "s"
    row["science_source"] = "s"
    with pytest.raises(ValueError, match="combined results changed"):
        f.family("a")
    f.write_json(tmp_path / "joint" / "a.json", [row])
    with pytest.raises(ValueError, match="specialist sources"):
        f.family("a")
    evidence["rows"].append(dict(name="new"))
    with pytest.raises(ValueError, match="shortlist changed"):
        f.family("a")
