import math

import numpy as np
import pytest
import torch

from climb.architecture import PairLookup, SLOTS, pair_slots
from climb.pair_usage import BINS, bin_indices, histogram, stratify, table_usage, valid_pairs


def test_lookups_ignore_context_boundaries_and_eos():
    x = np.array([1, 2, 3, 6, 4, 3, 6, 1, 2, 3, 4, 6, 6, 3, 4, 3], dtype=np.uint16)
    rows, ids = valid_pairs(x, 4, 6)
    assert rows.tolist() == [1, 2, 5, 9, 10, 14, 15]
    assert ids.tolist() == [8, 15, 27, 15, 22, 22, 27]
    counts, n = histogram(x, 4, 6)
    assert n == 7 and counts[15] == 2 and counts[27] == 2 and counts[22] == 2
    usage = table_usage(counts, 6)
    assert usage["unique_pairs"] == 4 and usage["unique_row_combinations"] == 4
    assert all(t["positions"] == 7 for t in usage["tables"])
    assert bin_indices(np.array([3, 2, 3, 6, 1], dtype=np.uint16), counts, 4, 6).tolist() == [
        0,
        1,
        2,
        -1,
        0,
    ]
    with pytest.raises(ValueError):
        valid_pairs(np.array([7]), 4, 6)


def test_joint_address_distinguishes_all_vocab_pairs():
    # A unit determinant modulo SLOTS gives a bijection on the full square.
    assert SLOTS > 32000 and math.gcd(1000002 * 130363 - 7919 * 46337, SLOTS) == 1


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_active_pair_indexes_match_model_even_for_high_ids(dtype):
    x = np.array([31999, 31000, 500, 1234, 6789], dtype=np.uint16)
    rows, ids = valid_pairs(x)
    a, b = pair_slots(ids // 32000, ids % 32000)
    assert (a < SLOTS).all() and (b < SLOTS).all()
    m = PairLookup(8)
    ids_seen = []

    def inspect(layer, args):
        ids_seen.append(args[0].tolist()[0])

    m.emb_a.register_forward_pre_hook(inspect)
    m.emb_b.register_forward_pre_hook(inspect)
    m(torch.tensor(x.astype(np.int64), dtype=dtype)[None])
    assert np.array_equal(a, np.array(ids_seen[0])[rows])
    assert np.array_equal(b, np.array(ids_seen[1])[rows])
    assert int(a[0]) == (31999 * 1000002 + 31000 * 7919) % SLOTS
    assert int(b[0]) == (31999 * 46337 + 31000 * 130363) % SLOTS


def test_stratified_rates_reconstruct_overall_delta():
    group = np.array([0, 1, 2, -1, 3, 4, 5, 2] * 3)
    a = (group >= 0) * 2.0
    b = (group >= 0) * (2.0 + group / 10)
    results = stratify({"x": a}, {"x": b}, {"x": group}, reps=50, block=8)["x"]
    assert set(results) == set(BINS)
    assert results["unseen"]["delta"] == pytest.approx(0.1)
    delta = sum(v["delta"] * v["labels"] for v in results.values())
    assert delta == pytest.approx((b - a).sum())
    b[3] = 2
    with pytest.raises(ValueError, match="ignored"):
        stratify({"x": a}, {"x": b}, {"x": group}, block=8)


def test_bin_totals_check_unconditioned_losses_and_counts():
    from climb.pair_usage import check_totals

    overall = {"text": dict(labels=4, reference=2, candidate=3, delta=1), "mean": dict(delta=1)}
    split = {
        "text": {
            "unseen": dict(labels=1, reference=5, candidate=6, delta=1),
            "1_to_9": dict(labels=3, reference=1, candidate=2, delta=1),
        }
    }
    check_totals(overall, split)
    split["text"]["unseen"]["delta"] = 1.1
    with pytest.raises(ValueError, match="result mismatch"):
        check_totals(overall, split)
    split["text"]["unseen"]["labels"] = 2
    with pytest.raises(ValueError, match="label count"):
        check_totals(overall, split)
    with pytest.raises(ValueError, match="domain mismatch"):
        check_totals(overall, {})


def test_feature_report_separates_control_and_intervention(tmp_path, monkeypatch):
    import json
    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    cache = tmp_path / "audit" / "pair_usage"
    cache.mkdir(parents=True)
    (cache / "usage.json").write_text(json.dumps(dict(groups_sha256="groups")))
    (cache / "snapshot-norms.json").write_text(
        json.dumps(
            dict(
                groups="groups",
                source="early",
                step=500,
                tokens=65536000,
                checkpoint="ckpt",
                stats={"all_pairs": {"median": 0.1}},
            )
        )
    )
    data = {"wiki": {"unseen": {"reference": 2.1, "candidate": 2.2}}}
    (cache / "e-vs-b.json").write_text(
        json.dumps(dict(groups_sha256="groups", reference="b", candidate="e", results=data))
    )
    path = tmp_path / "runs" / "e-pathways"
    path.mkdir(parents=True)
    receipt = dict(source={"source": "e"}, exposure={"groups": "groups"}, by_exposure=data)
    (path / "complete.json").write_text(json.dumps(receipt))
    norms, rows = report.pair_features()
    assert norms[0]["median"] == 0.1
    assert len(rows) == 2 and rows[0]["contrast"] != rows[1]["contrast"]
    assert rows[0]["reference_model"] == "b" and rows[1]["reference_model"] == "e"
    assert rows[1]["reference"] == 2.1
    receipt["exposure"]["groups"] = "unexpected"
    (path / "complete.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="group mismatch"):
        report.pair_features()


def test_pair_penalty_figure_uses_only_final_inference_comparison(tmp_path):
    import xml.etree.ElementTree as tree
    from climb.figures import pair_penalty
    from climb.runtime import DEV

    rows = [
        dict(
            model="e01-bigram-73m-500m",
            contrast="lookup disabled minus enabled",
            group=g,
            domain=k,
            low=-0.01,
            high=0.04,
            delta=0.02,
            labels=100,
        )
        for g in BINS
        for k in DEV
    ]
    pair_penalty({"pair_exposure": [*rows, {**rows[0], "contrast": "trained models"}]}, tmp_path)
    doc = tree.parse(tmp_path / "pair_penalty.svg")
    assert len(doc.findall(".//{*}circle")) == 28
    with pytest.raises(ValueError, match="incomplete"):
        pair_penalty({"pair_exposure": rows[:-1]}, tmp_path)
