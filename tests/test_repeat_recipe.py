import copy
import pytest

from climb import repeat_recipe as rr
from climb.trajectory import BASE, CHILDREN


def inputs(base):
    mix = dict(name="best", base=base, weight=0.25, science_source="sci", math_source="second")
    rows = [
        dict(name="sci", method="science", eligible=True, lineage="sci"),
        dict(name="first", method="math", eligible=True, lineage="first"),
        dict(name="second", method="rloo", eligible=True, lineage="first / second"),
    ]
    return mix, dict(base=base, rows=rows, selection={"science": "sci", "math": "second"})


@pytest.mark.parametrize("base", [BASE, *CHILDREN])
def test_repeat_uses_only_winning_pretraining_parent_and_both_selected_paths(base):
    mix, decision = inputs(base)
    recipe = rr.outline(mix, decision)
    names = [x["name"] for x in recipe]
    origin = rr.PARENTS[base]
    parents = [rr.PARENTS[BASE]] if base == BASE else [rr.PARENTS[BASE], origin]
    assert names == parents + ["s-science-1", "s-math-1", "s-math-2", "s-repeat"]
    assert recipe[-2]["parent"] == "s-math-1" and recipe[-2]["original_parent"] == "first"
    assert recipe[-3]["parent"] == recipe[-4]["parent"] == origin
    assert recipe[-1]["parent"] == origin
    assert recipe[-1]["components"] == {"s-science-1": 0.25, "s-math-2": 1.0}
    if base != BASE:
        assert recipe[1]["parent"] == rr.PARENTS[BASE]
    assert len([s for s in recipe if s["method"] == "blend"]) == 1


def test_repeat_rejects_an_alternate_blend_or_broken_chain():
    mix, decision = inputs(BASE)
    for change in [dict(weight=0.33), dict(base="released"), dict(math_source="first")]:
        with pytest.raises(ValueError):
            rr.outline(dict(mix, **change), decision)
    for idx, change in [
        (2, dict(eligible=False)),
        (2, dict(lineage="second / second")),
        (1, dict(method="science")),
    ]:
        bad = copy.deepcopy(decision)
        bad["rows"][idx].update(change)
        with pytest.raises(ValueError):
            rr.outline(mix, bad)


def test_repeat_matches_schedule_and_ignores_outcomes():
    a = {
        "progress/step": 1,
        "optim/lr": 0.000025,
        "progress/tokens": 5000,
        "progress/labels": 400,
        "progress/fraction": 1.0,
        "progress/epoch": 1,
        "train/batch_examples": 2,
        "progress/replay_positions": 2048,
        "progress/replay_targets": 256,
        "train/loss": 0.085,
    }
    assert rr.schedule("science", [a], [dict(a, **{"train/loss": 0.061})]) == 1
    for key in set(a) - {"train/loss"}:
        with pytest.raises(ValueError):
            rr.schedule("science", [a], [dict(a, **{key: 17})])
    with pytest.raises(ValueError):
        rr.schedule("math", [a], [])
    with pytest.raises(ValueError):
        rr.schedule("math", [a], [{k: v for k, v in a.items() if k != "progress/replay_positions"}])
    x = dict(a, **{"progress/groups": 128})
    y = dict(x, **{"progress/tokens": 2001, "progress/labels": 300})
    assert rr.schedule("rloo", [x], [y]) == 1
    with pytest.raises(ValueError):
        rr.schedule("rloo", [x], [dict(y, **{"progress/groups": 256})])


def test_pretraining_only_allows_new_seed_and_valid_parent():
    stage = rr.outline(*inputs(CHILDREN[1]))[1]
    a = dict(seed=1337, data_seed=1337, initial={"source": BASE}, lr=0.0012, steps=3815, recipe="fresh")
    b = dict(a, seed=7331, initial={"source": rr.PARENTS[BASE]})
    rr.match_configs(stage, a, b)
    for key, value in [
        ("lr", 0.0024),
        ("recipe", "repeat"),
        ("seed", 1337),
        ("data_seed", 7331),
        ("initial", dict(source=BASE)),
    ]:
        with pytest.raises(ValueError):
            rr.match_configs(stage, a, dict(b, **{key: value}))


def test_pretraining_checks_the_targets_and_both_learning_rates_on_every_step():
    line = {
        "progress/step": 1,
        "progress/phase": 0,
        "progress/tokens": 16,
        "train/labels": 12,
        "progress/fraction": 0.5,
        "optim/lr": 0.0048,
        "optim/muon_lr": 0.0024,
    }
    end = {**line, "progress/step": 2, "progress/tokens": 32, "progress/fraction": 1.0}
    assert rr.schedule("pretrain", [line, end], [line, end]) == 2
    for key in line:
        with pytest.raises(ValueError):
            rr.schedule("pretrain", [line, end], [{**line, key: -1}, end])


def test_task_seed_order_and_teacher_are_part_of_the_recipe():
    stage = rr.outline(*inputs(BASE))[1]
    source = dict(
        method="science",
        initial=dict(source=BASE, sha256="a"),
        seed=1337,
        order_sha256="batch",
        retain_kl=2,
        reference="a",
    )
    repeated = dict(source, initial=dict(source=rr.PARENTS[BASE], sha256="b"), reference="b")
    rr.match_configs(stage, source, repeated)
    for change in (dict(seed=7331), dict(reference="a"), dict(order_sha256="changed"), dict(retain_kl=0.5)):
        with pytest.raises(ValueError):
            rr.match_configs(stage, source, dict(repeated, **change))


def test_receipt_seals_only_before_a_test_and_can_be_checked_later(tmp_path, monkeypatch):
    receipt = tmp_path / "plan.json"
    frozen = tmp_path / "frozen.json"
    monkeypatch.setattr(rr.selection, "LOCAL", frozen)
    monkeypatch.setattr(rr.selection, "test_runs", lambda: [])
    row = dict(name="same")
    rr.commit(receipt, row)
    frozen.touch()
    rr.commit(receipt, row)
    with pytest.raises(ValueError):
        rr.commit(receipt, dict(name="other"))
    with pytest.raises(ValueError):
        rr.commit(tmp_path / "late.json", row)
    frozen.unlink()
    monkeypatch.setattr(rr.selection, "test_runs", lambda: ["scored"])
    with pytest.raises(ValueError):
        rr.commit(tmp_path / "late.json", row)
