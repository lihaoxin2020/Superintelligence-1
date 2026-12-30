import json

import pytest

from climb import selection


def test_selection_requires_clear_roles():
    assert selection.parse_roles(["reference=released", "science=blue"]) == dict(
        reference="released", science="blue"
    )
    for labels in [["name"], ["=model"], ["x="], ["a=1", "a=2"], ["parent=../private"]]:
        with pytest.raises(ValueError):
            selection.parse_roles(labels)


def test_preview_does_not_freeze_and_freeze_is_exclusive(monkeypatch, tmp_path):
    out = tmp_path / "selection.json"
    roles = {"math": {"primary": "blue", "specialist": "blue"}, "choices": {"primary": "sky"}}
    monkeypatch.setattr(selection, "test_runs", lambda: [])
    monkeypatch.setattr(selection, "evaluator", lambda: {"math": {}, "choices": {}})
    monkeypatch.setattr(selection, "revision", lambda: "abc")

    def fake_lineage(name, nodes):
        nodes[name] = {"base": name, "sha256": "abc"}

    monkeypatch.setattr(selection, "lineage", fake_lineage)
    s = selection.freeze(roles, out, preview=True)
    assert set(s["runs"]) == {"blue-math-test", "sky-test"} and not out.exists()
    selection.freeze(roles, out)
    assert json.loads(out.read_text())["roles"] == roles
    with pytest.raises(FileExistsError):
        selection.freeze(roles, out)
    monkeypatch.setattr(selection, "test_runs", lambda: ["sky-test"])
    with pytest.raises(ValueError, match="already present"):
        selection.freeze(roles, tmp_path / "other.json")
    with pytest.raises(ValueError, match="missing or unexpected"):
        selection.check(out)
    monkeypatch.setattr(selection, "evaluator", lambda: {"math": {"budget": 1024}})
    with pytest.raises(ValueError, match="settings"):
        selection.check(out)


def test_eval_name_collision(monkeypatch):
    monkeypatch.setattr(selection, "lineage", lambda *_: None)
    with pytest.raises(ValueError, match="collision"):
        selection.plan({"choices": {"primary": "a-math"}, "math": {"primary": "a"}})
