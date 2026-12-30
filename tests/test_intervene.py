import math

import pytest
import torch

from climb.intervene import calibration, distribution, fixed_gates, gates, weights, zero_parameters
from climb.runtime import experiment_config
from model import Model


def tiny():
    torch.manual_seed(19)
    return Model(
        experiment_config(
            attn_res_blocks=2, vocab_size=32, d_model=32, n_heads=4, n_kv_heads=2, n_layers=4, d_ff=64
        )
    ).eval()


@torch.no_grad()
def test_uniform_routing_is_unchanged_by_fixing_the_means():
    model = tiny()
    ids = torch.randint(0, 32, (2, 16))
    reference = model(ids)
    stats = calibration(model, ids)
    assert len(stats) == 9
    for record in stats.values():
        assert sum(record["mean"]) == pytest.approx(1)
        assert record["entropy"] == pytest.approx(math.log(len(record["mean"])), abs=1e-5)
        assert record["variation"] < 1e-6
    with fixed_gates(model, stats):
        torch.testing.assert_close(reference, model(ids))
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in gates(model).values())


@torch.no_grad()
def test_learned_routing_and_zeroing_restore_the_original():
    model = tiny()
    ids = torch.randint(0, 32, (2, 16))
    baseline = model(ids)
    layer = model.final_attn_res
    layer.query.normal_(0, 0.3)
    learned = model(ids)
    assert not torch.allclose(baseline, learned)
    stats = calibration(model, ids)
    assert stats["final_attn_res"]["variation"] > 0
    with fixed_gates(model, stats):
        assert not torch.allclose(learned, model(ids))
    with pytest.raises(RuntimeError):
        with zero_parameters([layer.query]):
            torch.testing.assert_close(baseline, model(ids))
            raise RuntimeError("interrupted")
    torch.testing.assert_close(learned, model(ids))
    assert not layer._forward_hooks


def test_one_source_and_one_hot_weights():
    x = torch.zeros((2, 4, 32))
    one = weights(tiny().final_attn_res, ([x], None))
    torch.testing.assert_close(one, torch.ones(1, 2, 4))
    record = distribution(torch.eye(2).view(2, 2, 1))
    assert record["peak"] == 1 and record["entropy"] == 0
    assert record["variation"] == 0.5


def test_only_saved_and_evaluated_snapshots(tmp_path, monkeypatch):
    import json
    from climb import intervene

    monkeypatch.setattr(intervene, "run_dir", lambda name: tmp_path / name)
    folder = tmp_path / "snapshot-e01-0500"
    folder.mkdir()
    (folder / "training.json").write_text(json.dumps({"dataset": {"sha256": "src"}}))
    state = dict(
        stage="pretrain",
        step=500,
        tokens_seen=65536000,
        complete=False,
        metrics={"progress/tokens": 65536000, "sha256_data": "src", "val/mean_loss": 3.1},
    )
    torch.save(state, folder / "latest.pt")
    assert intervene.snapshot_parent(folder.name, {"step": 500}) == state["metrics"]
    with pytest.raises(ValueError, match="evaluated"):
        intervene.snapshot_parent(folder.name, {"step": 1000})
    state["metrics"].pop("val/mean_loss")
    torch.save(state, folder / "latest.pt")
    with pytest.raises(ValueError, match="evaluated"):
        intervene.snapshot_parent(folder.name, {"step": 500})
    with pytest.raises(ValueError, match="saved snapshot"):
        intervene.snapshot_parent("e01", {"step": 500})
