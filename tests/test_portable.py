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


@pytest.mark.parametrize("with_support", [False, True])
def test_unlabeled_uses_evaluator_rules(with_support):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from climb.choices import example, score
    from climb.portable import rank_options

    torch.manual_seed(47)
    cfg = experiment_config(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=64
    )
    m = architecture(cfg).eval()
    words = "Question: What floats? Answer: stone wood iron a boat Some things float.".split()
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    q = "What floats?"
    options = ["stone", "wood", "iron", "a boat"]
    context = "   Some things float." if with_support else None
    if with_support:
        template = example(
            "sciq",
            dict(
                question=q,
                support=context,
                correct_answer=options[-1],
                **{f"distractor{i+1}": v for i, v in enumerate(options[:-1])},
            ),
        )
    else:
        template = example(
            "arc_challenge", dict(question=q, choices=dict(label=list("abcd"), text=options), answerKey="d")
        )
    expected = score(m, tok, [template])[0]
    got = rank_options(m, tok, q, options, context)
    assert got["total"] == options[expected["raw"]]
    assert got["per_character"] == options[expected["norm"]]
    assert [r["total"] for r in got["scores"]] == pytest.approx(expected["scores"])
    assert [r["tokens"] for r in got["scores"]] == [1, 1, 1, 2]
    assert [r["per_character"] for r in got["scores"]] == pytest.approx(
        [s / len(t) for s, t in zip(expected["scores"], options, strict=True)]
    )
    with pytest.raises(ValueError, match="truncation"):
        rank_options(m, tok, q, options, "wood " * 64)
    for choices in (["wood"], ["wood", " wood"], ["", "stone"]):
        with pytest.raises(ValueError, match="distinct"):
            rank_options(m, tok, q, choices)
