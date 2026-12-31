import numpy as np
import pytest

from climb.explanations import effects, pool_spec, prompt_check


def observations(matrix):
    return [[{"id": i, "correct": v} for i, v in enumerate(row)] for row in matrix]


def test_shortening_can_have_opposite_effects_on_the_two_sources():
    # One interaction on the last question. All four arms see the same two questions.
    rows = observations([[0, 0], [1, 1], [0, 1], [1, 0]])
    result = effects(rows, reps=200)
    assert result["originals"]["delta"] == 0.5
    assert result["rewrites"]["delta"] == 0
    assert result["both"]["delta"] == 0.5
    assert result["interaction"]["delta"] == -1
    filtered = effects(rows, excluded=[1], reps=200)
    assert filtered["originals"] == dict(n=1, delta=1, low=1, high=1)
    assert filtered["interaction"]["low"] == filtered["interaction"]["high"] == 0
    with pytest.raises(ValueError, match="selection"):
        effects(rows, [0, 1])
    with pytest.raises(ValueError, match="selection"):
        effects(rows, [2])
    rows[1][1]["id"] = 0
    with pytest.raises(ValueError, match="unpaired"):
        effects(rows)


def test_identical_changes_cancel_before_resampling():
    result = effects(observations([[1, 0], [0, 1], [1, 0], [0, 1]]), reps=100)
    for key in ("rewrites", "interaction"):
        assert result[key]["low"] == result[key]["high"] == 0
    with pytest.raises(ValueError, match="binary"):
        effects(observations([[0], [2], [1], [1]]))


def test_training_prompts_and_order_are_protected():
    long = [(np.array([1, 2, 3]), 1), (np.array([5, 4, 3]), 1)]
    short = [(np.array([1, 4]), 1), long[1]]
    assert prompt_check(long, short) == 1
    with pytest.raises(ValueError, match="different training"):
        prompt_check(long, short[::-1])
    with pytest.raises(ValueError, match="shorter"):
        prompt_check(short, long)
    with pytest.raises(ValueError, match="no solutions"):
        prompt_check(long, long)
    assert len(set(map(pool_spec, range(4)))) == 4
    assert pool_spec(0) == "gsm*2,agreed,rephrased,gsm_aug,stories,orca"
    assert pool_spec(3) == "equations*2,agreed,rephrased_equations,gsm_aug,stories,orca"


def test_report_exports_distinct_recipe_rows_and_checksums(tmp_path, monkeypatch):
    import json
    from climb import report
    from climb.fetch import digest

    monkeypatch.setattr(report, "ROOT", tmp_path)
    audit = tmp_path / "audit"
    directory = audit / "explanations"
    directory.mkdir(parents=True)
    assert report.explanation_records() == ([], [])
    near = audit / "near-math.json"
    near.write_text("{}")
    samples = []
    for i in range(4):
        folder = tmp_path / "runs" / str(i)
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(json.dumps(dict(checkpoint_sha256="x" + str(i))))
        samples.append(
            {"name": str(i), "sha256": "x" + str(i), "gsm8k-dev": {"n": 512}, "openmath-proxy": {"n": 1024}}
        )
    path = directory / "released.json"
    path.write_text(
        json.dumps(
            dict(
                parent="released",
                models=samples,
                contrasts=[{}] * 16,
                seed=1,
                reps=10,
                excluded_digest=digest(near),
            )
        )
    )
    rows, stats = report.explanation_records()
    assert len(rows) == 4 and len(stats) == 16
    assert all(t["gsm8k-dev/n"] == 512 for t in rows)
    assert [r["short_originals"] for r in rows] == [False, True] * 2
    assert [r["short_rewrites"] for r in rows] == [False, False, True, True]
    near.write_text("changed")
    with pytest.raises(ValueError, match="incomplete"):
        report.explanation_records()
