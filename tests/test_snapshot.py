import json
import pytest
import torch

from climb import checkpoint


def test_no_test_access_for_snapshots():
    with pytest.raises(ValueError, match="development"):
        checkpoint.development_snapshot("snapshot-model-1234", "test")
    with pytest.raises(ValueError, match="development"):
        checkpoint.development_snapshot("model", "dev")


@pytest.mark.parametrize("steps", [1, [1, 2, 3]])
def test_intermediate_metrics_match_run(monkeypatch, tmp_path, steps):
    monkeypatch.setattr(checkpoint, "ROOT", tmp_path)
    name = "snapshot-model-0001"
    parent = tmp_path / "runs" / "model"
    folder = tmp_path / "runs" / name
    meta = dict(run_id="abc", args=dict(name="model", snapshot_step=steps))
    for dest in (parent, folder):
        dest.mkdir(parents=True)
        (dest / "training.json").write_text(json.dumps(meta))
    (parent / "run.json").write_text(json.dumps(dict(id="abc", config=dict(data_hash="123"))))
    metrics = {"progress/tokens": 100, "progress/step": 1, "val/mean_loss": 3.14}
    journal = parent / "metrics.jsonl"
    journal.write_text(json.dumps(metrics) + "\n")
    torch.save(
        dict(
            step=1,
            tokens_seen=100,
            stage="pretrain",
            complete=False,
            metrics=dict(metrics, sha256_data="123"),
        ),
        folder / "latest.pt",
    )
    assert checkpoint.development_snapshot(name, "dev") == dict(
        parent="model", step=1, tokens=100, loss=3.14
    )
    journal.write_text(json.dumps({**metrics, "val/mean_loss": 3.15}) + "\n")
    with pytest.raises(ValueError, match="metrics"):
        checkpoint.development_snapshot(name, "dev")
    (folder / "training.json").write_text(json.dumps(dict(meta, run_id="wrong")))
    with pytest.raises(ValueError, match="disagree"):
        checkpoint.development_snapshot(name, "dev")
