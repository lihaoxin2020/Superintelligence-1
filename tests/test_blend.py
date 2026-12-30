import copy
import json

import pytest
import torch

import climb.blend as blend
from climb.runtime import experiment_config
from model import Model


def tiny(vocab=64):
    return Model(
        experiment_config(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64)
    )


@torch.no_grad()
def test_blend_counts_tied_embedding_once():
    original = tiny()
    left = copy.deepcopy(original)
    right = copy.deepcopy(original)
    left.tok_emb.weight.add_(0.25)
    right.tok_emb.weight.sub_(0.125)
    expected = original.tok_emb.weight.clone() + 0.09375
    stats = blend.combine(original, [(0.5, left), (0.25, right)])
    assert original.lm_head.weight is original.tok_emb.weight
    torch.testing.assert_close(original.lm_head.weight, expected)
    assert stats["blend/cosine"] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="shape"):
        blend.combine(original, [(1.0, tiny(68))])
    with pytest.raises(ValueError, match="finite"):
        blend.combine(original, [(float("nan"), left)])


def test_check_full_parent_chain(monkeypatch, tmp_path):
    monkeypatch.setattr(blend, "run_dir", lambda name: tmp_path / name)

    def save(name, sha, parent):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "complete.json").write_text(
            json.dumps(dict(checkpoint_sha256=sha, source=parent))
        )
        return dict(sha256=sha, source=name)

    base = dict(sha256="parent", source="public/release")
    fit = save("fit", "f", base)
    branch = save("second", "s", fit)
    blend.require_ancestor("parent", branch)
    with pytest.raises(ValueError, match="share"):
        blend.require_ancestor("unrelated", branch)
    save("fit", "f", branch)
    with pytest.raises(ValueError, match="cycle"):
        blend.require_ancestor("parent", branch)
    save("fit", "other", base)
    with pytest.raises(ValueError, match="parent"):
        blend.require_ancestor("parent", branch)


@torch.no_grad()
def test_rebuild_blend_and_reject_mutation(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from checkpoints import build_payload, save_payload
    from climb import checkpoint, verify_blend
    from climb.fetch import digest
    from climb.runtime import write_json

    for module in (checkpoint, verify_blend):
        monkeypatch.setattr(module, "ROOT", tmp_path)

    class Recorder:
        def __init__(self, folder, setup, *args, **kwargs):
            self.folder = folder
            folder.mkdir()
            write_json(folder / "run.json", dict(id="mock", config=setup))

        def log(self, metrics):
            (self.folder / "metrics.jsonl").write_text(json.dumps(dict(utc="mock", **metrics)) + "\n")

        def close(self, *args):
            pass

    monkeypatch.setattr(blend, "Journal", Recorder)
    initial = tiny()
    for name, amount in (("base", 0), ("specialist", 0.008), ("other", -0.002)):
        model = copy.deepcopy(initial)
        model.tok_emb.weight.add_(amount)
        folder = checkpoint.run_dir(name)
        path = folder / "latest.pt"
        save_payload(str(path), build_payload(model.cfg, "fit", 1, model, complete=True))
        receipt = dict(checkpoint_sha256=digest(path))
        if name != "base":
            receipt.update(source=checkpoint.load_model("base", "cpu")[1])
        write_json(folder / "complete.json", receipt)
    blend.build(
        SimpleNamespace(
            name="joined", base="base", component=["specialist=0.25", "other=1"], wandb="disabled"
        )
    )
    proof = verify_blend.verify("joined")
    assert proof["tensors"] == len(initial.state_dict()) and len(proof["parents"]) == 3
    saved, _ = checkpoint.load_model("joined", "cpu")
    torch.testing.assert_close(saved.tok_emb.weight, initial.tok_emb.weight)

    folder = checkpoint.run_dir("joined")
    path = folder / "latest.pt"
    receipt = json.loads((folder / "complete.json").read_text())
    saved.tok_emb.weight[0, 0].add_(0.001)
    save_payload(str(path), build_payload(saved.cfg, "blend", 0, saved, complete=True))
    receipt.update(checkpoint_sha256=digest(path))
    write_json(folder / "complete.json", receipt)
    with pytest.raises(ValueError, match="changed tensor"):
        verify_blend.verify("joined")
