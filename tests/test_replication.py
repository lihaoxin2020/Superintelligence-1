import pytest

from climb.choices import HEADLINE, SCIENCE
from climb.replication import matched_settings, summarize
from climb.runtime import DEV


def test_tuned_settings_only_allow_an_initialization_change():
    a = dict(
        seed=1337,
        lr=0.0048,
        muon_lr=0.0024,
        micro=16,
        accumulation=4,
        attn_res_blocks=0,
        dynamic_muon=True,
        data_seed=1337,
    )
    b = dict(a, seed=7331)
    training = [{"seed": c["seed"]} for c in (a, b)]
    matched_settings([a, b], training, False)
    with pytest.raises(ValueError, match="settings"):
        matched_settings([a, dict(b, data_seed=7331)], training, False)
    with pytest.raises(ValueError, match="wrong seeds"):
        matched_settings([a, a], training, False)
    with pytest.raises(ValueError, match="execution path"):
        matched_settings([a, b], training, True)
    routed = [dict(x, attn_res_blocks=5, route_kernel=True, pack_projections=True) for x in (a, b)]
    matched_settings(routed, training, True)


def test_pooled_estimates_use_label_weights_and_item_pairs_across_both_seeds():
    def model(name, value, correct):
        return dict(
            name=name,
            sha256=name,
            evaluator="dev",
            blocks={d: [[value, 1], [value, 3]] for d in DEV},
            questions={t: [dict(id=1, gold=0, **{HEADLINE[t]: correct})] for t in SCIENCE},
        )

    left = [model("a", 6, 0), model("b", 8, 1)]
    right = [model("c", 4, 1), model("d", 9, 0)]
    info = summarize(left, right, reps=100)["results"]
    assert info["mean"]["delta"] == -0.25
    assert info["mean"]["first_seed"] == -1 and info["mean"]["second_seed"] == 0.5
    assert info["science"]["first_seed"] == 1 and info["science"]["second_seed"] == -1
    assert info["science"]["low"] == info["science"]["high"] == 0
    right[0]["questions"][SCIENCE[0]][0]["gold"] = 1
    with pytest.raises(ValueError, match="labels"):
        summarize(left, right, reps=100)
