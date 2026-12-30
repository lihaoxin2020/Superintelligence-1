import pytest
import torch

from climb.architecture import architecture
from climb.portable import read_weights, write_weights
from climb.runtime import experiment_config


@pytest.mark.parametrize("bigram, blocks", [(False, 0), (True, 0), (False, 2)])
def test_roundtrip_and_integrity(tmp_path, bigram, blocks):
    cfg = experiment_config(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=96,
        bigram=bigram,
        attn_res_blocks=blocks,
    )
    original = architecture(cfg).eval()
    meta = write_weights(original, tmp_path)
    model = read_weights(tmp_path, meta)
    assert model.lm_head.weight is model.tok_emb.weight
    ids = torch.tensor([[1, 7, 23, 62]])
    assert torch.equal(original(ids), model(ids))
    with pytest.raises(ValueError, match="checksum"):
        read_weights(tmp_path, dict(meta, weights_sha256="invalid"))
    if bigram:
        assert meta["pair_lookup"] == {"scheme": "linear-v2", "rows": 60928, "width": 16}
        for other in (None, {**meta["pair_lookup"], "scheme": "different"}):
            with pytest.raises(ValueError, match="bigram lookup"):
                read_weights(tmp_path, dict(meta, pair_lookup=other))
    else:
        assert "pair_lookup" not in meta
