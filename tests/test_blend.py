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
