import pytest
import torch

from climb.decode import Decoder
from climb.runtime import experiment_config
from model import Model


def small(blocks=0):
    torch.manual_seed(13)
    cfg = experiment_config(
        vocab_size=128,
        d_model=64,
        d_ff=96,
        n_heads=4,
        n_kv_heads=2,
        n_layers=4,
        sliding_window=4,
        global_attention_every=2,
        max_seq_len=48,
        attn_res_blocks=blocks,
    )
    return Model(cfg).eval()


@torch.inference_mode()
@pytest.mark.parametrize("blocks", [0, 2])
def test_decoder_logits_match_unpadded_full_sequence(blocks):
    m = small(blocks)
    decoder = Decoder(m, 4, 32, stops=())
    originals = [layer.attn for layer in m.layers]
    prompts = [[2, 3, 4, 7, 9, 1], [22], [1, 2, 11]]
    current = [p[:] for p in prompts]
    logits = decoder.prefill(prompts)
    for step in range(9):
        for i, seq in enumerate(current):
            expected = m(torch.tensor([seq]))[0, -1]
            torch.testing.assert_close(logits[i, 0], expected, rtol=1e-4, atol=3e-6)
            seq.append(int(expected.argmax()))
        with decoder.use_cache():
            logits = decoder.step()
    assert originals == [layer.attn for layer in m.layers]
    generated = decoder.generate(prompts, 9)
    assert generated == [x[len(p) :] for x, p in zip(current, prompts)]
    assert decoder.generate(prompts[:2], 9) == generated[:2]


def test_stop_and_limits():
    m = small()
    decoder = Decoder(m, 1, 16, stops=range(128))
    assert decoder.generate([[3, 4]], 6) == [[]]
    kept = decoder.generate([[3, 4]], 6, include_stop=True)
    assert kept == [[int(m(torch.tensor([[3,4]]))[0,-1].argmax())]]
    # A length limit without a stop must not add a token.
    long = Decoder(m, 1, 16, stops=())
    assert long.generate([[3,4]], 3, include_stop=True) == long.generate([[3,4]], 3)
    with pytest.raises(ValueError):
        decoder.generate([[3, 4]], 15)
    with pytest.raises(ValueError):
        decoder.generate([[3, 4], [5]], 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph verification")
@torch.inference_mode()
def test_cuda_replay_matches_dynamic_values_across_batches():
    m = small().cuda().bfloat16()
    a = Decoder(m, 4, 32, graph=True, stops=())
    b = Decoder(m, 4, 32, graph=False, stops=())
    for prompts in ([[3, 93, 10, 23], [1, 23, 35]], [[3, 23]], [[4], [5], [6], [7]]):
        assert a.generate(prompts, 17) == b.generate(prompts, 17)
    assert a.graph is not None


def test_greedy_answer_parsing_and_prompt():
    from climb.math_eval import answer_record, chat_prompt

    assert "Reasoning effort: medium" in chat_prompt("Total?")
    assert chat_prompt("Total?").endswith("<|assistant|>\n")
    assert answer_record(0, r"\boxed{1,234}", "1234", 12, 512)["correct"]
    assert answer_record(0, r"\boxed{43} then \boxed{42}", "42", 12, 512)["correct"]
    assert answer_record(0, r"\boxed{\frac{3}{4}}", "0.75", 12, 512)["correct"]
    bad = answer_record(0, "maybe 16", "16", 512, 512)
    assert bad["correct"] == 0 and bad["valid"] == 0 and bad["at_limit"] == 1


def test_math_diagnostics_never_change_the_denominator():
    from climb.math_eval import by_calculations, answer_record

    records = [
        answer_record(i, r"<think>x</think> \boxed{9}" if i % 2 else "", "9", 5, 10) for i in range(5)
    ]
    refs = [{"answer": "<<1+2=3>>" * count} for count in [2, 3, 4, 5, 1]]
    assert sum(r["think_and_boxed"] for r in records) == 2
    summary = by_calculations(records, refs)
    assert summary["calc_0to2_n"] == 2
    assert summary["calc_3to4_pass1"] == 0.5
    assert summary["calc_5plus_pass1"] == 1
    assert sum(n for k, n in summary.items() if k.endswith("_n")) == len(records)
    with pytest.raises(ValueError):
        by_calculations(records[::-1], refs)
