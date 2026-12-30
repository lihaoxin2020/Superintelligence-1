import pytest

from climb.shortlist import family, pick, exclude
from climb.fetch import SOURCES


def science(name, score, loss):
    return dict(name=name, method="science", science=score, text_delta=loss, eligible=True)


def math(name, gsm, proxy, loss=0.2, eligible=True):
    return dict(name=name, method="math", gsm=gsm, proxy=proxy, text_delta=loss, eligible=eligible)


def test_selection_rule_and_boundary():
    scores = [
        science("x", 0.6, 0.31),
        science("y", 0.59, 0.11),
        science("z", 0.5899, 0.01),
        math("a", 0.45, 0.29),
        math("b", 0.38, 0.30),
        math("c", 0.39, 0.30),
        math("d", 0.6, 0.65, eligible=False),
    ]
    result = dict(top_science="x", science="y", math="c")
    assert pick(scores) == pick(scores[::-1]) == result
    with pytest.raises(ValueError, match="branches"):
        pick(scores[:3])


def test_children_of_different_parents_are_not_pooled():
    rows = {
        "blue": dict(method="math", parent="long-run"),
        "blue2": dict(method="rloo", parent="blue"),
        "long-run": dict(method="pretrain", parent="first"),
        "green": dict(method="science", parent=SOURCES["released"]["repo"]),
        "first": dict(method="pretrain", parent=None),
    }
    assert family(rows, "long-run") == {"blue": ["blue"], "blue2": ["blue", "blue2"]}
    assert family(rows, "first") == {}
    assert family(rows, "released") == {"green": ["green"]}
    rows["blue"]["parent"] = "blue2"
    with pytest.raises(ValueError, match="cycle"):
        family(rows, "long-run")


def test_timing_runs_and_replication_do_not_enter_joint_selection():
    cfg = dict(method="rloo", seed=1337, cache="bf16")
    assert not exclude(cfg, 64)
    assert exclude({**cfg, "cache": "fp8"}, 64)
    assert exclude({**cfg, "minimum": 32}, 64)
    assert not exclude({**cfg, "minimum": 32}, 128)
    assert exclude({**cfg, "seed": 7331}, 64)
    assert not exclude(dict(method="science"), 64)
