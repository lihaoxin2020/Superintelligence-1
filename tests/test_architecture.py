"""Parameter accounting and isolation checks for the exact-size bigram ablation."""
import pytest
import torch

from climb.architecture import EOS, architecture
from climb.decode import Decoder
from climb.runtime import experiment_config, nparams
from train import build_optimizers


def small():
    cfg = experiment_config(
        d_model=32,
        vocab_size=128,
        d_ff=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        sliding_window=3,
        max_seq_len=32,
        bigram=True,
    )
    torch.manual_seed(72)
    model = architecture(cfg)
    # At initialization the projection is zero. Enable it to exercise the new path.
    torch.nn.init.normal_(model.pair.proj.weight, std=0.3)
    return model.eval()


def test_parameter_accounting():
    with torch.device("meta"):
        base = architecture(experiment_config())
        cfg = experiment_config(bigram=True, d_ff=1344)
        m = architecture(cfg)
        assert nparams(base) == nparams(m) == 72_903_699
        assert nparams(m.pair) == 3 * 20 * 512 * (1408 - 1344) == 1_966_080
        assert m.tok_emb.weight is m.lm_head.weight
        params = [p for opt in build_optimizers(m, cfg) for g in opt.param_groups for p in g["params"]]
        assert sorted(map(id, params)) == sorted(map(id, m.parameters()))
        assert nparams(architecture(experiment_config(attn_res_blocks=5))) < 100_000_000


def test_pair_cannot_cross_eos_or_left_padding():
    m = small()
    x = torch.tensor([[5, 11, EOS, 13, 14, 15]])
    features = m.pair(x)
    assert not features[:, 0].any() and not features[:, 3].any()
    assert features[:, 1].abs().max() > 0
    y = x.clone()
    y[:, 4] = 7
    assert torch.equal(features[:, :4], m.pair(y)[:, :4])
    padded = torch.tensor([[0, 0, 2, 3, 4, 5]])
    left = m.pair(padded, valid=padded.ne(0))
    assert not left[:, :3].any()
    torch.testing.assert_close(left[:, 2:], m.pair(padded[:, 2:]))


@torch.inference_mode()
def test_both_decoder_paths_match_full_logits():
    m = small()
    ids = torch.tensor([[4, 15, 91, 84, 71, 11, 28, 33, 2]])
    full = m(ids)
    cache = None
    for i in range(ids.shape[1]):
        step, cache = m(ids[:, i : i + 1], use_cache=True, past_key_values=cache)
        torch.testing.assert_close(step[:, 0], full[:, i], rtol=1e-4, atol=2e-5)
    with pytest.raises(ValueError, match="previous token"):
        m(ids[:, :1], past_key_values=list(cache))
    decoder = Decoder(m, 3, 24, stops=())
    prompts = [[4, 31], [54, 5, 12, 13], [7]]
    outputs = decoder.generate(prompts, 9)
    for prompt, output in zip(prompts, outputs):
        seq = prompt[:]
        for t in output:
            assert int(m(torch.tensor([seq]))[0, -1].argmax()) == t
            seq.append(t)
