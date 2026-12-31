import pytest
import torch

from climb.architecture import architecture, projection_widths
from climb.head_pairs import HISTORY, N_PARAMS, check_shapes, compare_steps, validate_settings
from climb.projections import enable_packing
from climb.runtime import experiment_config, nparams


def test_full_and_grouped_kv_move_weights_with_exact_parameter_count():
    with torch.device("meta"):
        base, full = (
            architecture(experiment_config(attn_res_blocks=5, **projection_widths(full_kv=flag)))
            for flag in (False, True)
        )
        assert nparams(base) == nparams(full) == N_PARAMS
        for m in (base, full):
            check_shapes(m.state_dict(), vars(m.cfg))
        with pytest.raises(ValueError, match="invalid KV"):
            check_shapes(base.state_dict(), vars(full.cfg))
        with pytest.raises(ValueError, match="invalid feed-forward"):
            check_shapes(full.state_dict(), dict(vars(full.cfg), d_ff=1408))
        for a, b in zip(base.layers, full.layers, strict=True):
            assert nparams(b.attn) - nparams(a.attn) == 393216
            assert nparams(a.mlp) - nparams(b.mlp) == 393216
            assert a.attn.n_rep == 4 and b.attn.n_rep == 1
        assert full.lm_head.weight is full.tok_emb.weight
        assert projection_widths(bigram=True) == dict(d_ff=1344, n_kv_heads=2)
    with pytest.raises(ValueError):
        projection_widths(full_kv=True, bigram=True)


def test_packed_projections_preserve_full_head_output_and_gradients():
    cfg = experiment_config(
        d_model=64,
        n_heads=4,
        n_kv_heads=4,
        n_layers=2,
        d_ff=64,
        vocab_size=256,
        max_seq_len=32,
        attn_res_blocks=2,
        sliding_window=8,
        global_attention_every=2,
    )
    torch.manual_seed(77)
    model = architecture(cfg).train()
    ids = torch.randint(0, 250, (2, 16))

    def evaluate():
        model.zero_grad(set_to_none=True)
        out = model(ids)
        out.square().mean().backward()
        return [out.detach(), *(w.grad.detach().clone() for w in model.parameters() if w.grad is not None)]

    before = evaluate()
    enable_packing(model)
    for a, b in zip(before, evaluate(), strict=True):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)


def test_head_settings_check_rejects_data_rate_and_target_changes():
    ref = vars(experiment_config(attn_res_blocks=5, micro_batch_size=16, grad_accum_steps=4))
    alt = dict(ref, d_ff=1152, n_kv_heads=8)
    validate_settings(ref, alt)
    validate_settings(ref, dict(alt, micro_batch_size=8, grad_accum_steps=8))
    for k, v in (
        ("seed", 42),
        ("lr", 0.001),
        ("grad_accum_steps", 8),
        ("d_ff", 1408),
        ("attn_res_blocks", 3),
    ):
        with pytest.raises(ValueError):
            validate_settings(ref, dict(alt, **{k: v}))
    steps = [dict.fromkeys(HISTORY, i) for i in range(3815)]
    compare_steps(steps, steps)
    for field in HISTORY:
        with pytest.raises(ValueError, match="learning rates"):
            compare_steps(steps, [dict(steps[0], **{field: 1}), *steps[1:]])


def test_forced_comparison_alternates_positions_and_counts_bf16_bytes():
    from climb.head_cache import schedule, summarize, STEPS, ROUNDS

    cfg = schedule(1, 128, 2048)
    reverse = schedule(2, 128, 2048)
    assert cfg["cache_bytes"] == dict(grouped=2684354560, full=10737418240)
    rows = []
    for i, order in enumerate(cfg["order"], 1):
        assert reverse["order"][i - 1] == list(reversed(order))
        ctx = cfg["prefix"] + cfg["warmup"] + i * STEPS
        row = {"progress/tokens": i * 128 * STEPS, "context": ctx, "round": i}
        for slot, key in enumerate(order):
            sec = 0.2 if key == "full" else 0.1
            row.update(
                {
                    "order/" + key: slot,
                    "cursor/" + key: ctx,
                    key + "/seconds": sec,
                    key + "/tps": 128 * STEPS / sec,
                }
            )
        rows.append(row)
    assert len(rows) == ROUNDS and ctx == 2048
    assert summarize(cfg, rows)["total/grouped_speedup"] == pytest.approx(1)
    for field in ["progress/tokens", "cursor/grouped", "order/full", "full/tps", "context", "round"]:
        with pytest.raises(ValueError):
            summarize(cfg, [dict(rows[0], **{field: -1}), *rows[1:]])
    with pytest.raises(ValueError):
        summarize(dict(cfg, order=reverse["order"]), rows)
    with pytest.raises(ValueError):
        summarize(dict(cfg, cache_bytes=dict(grouped=1, full=4)), rows)


def miniature_model(kv_heads):
    return architecture(
        experiment_config(
            n_heads=4,
            n_kv_heads=kv_heads,
            n_layers=4,
            d_model=128,
            d_ff=128,
            attn_res_blocks=2,
            sliding_window=8,
            global_attention_every=2,
            max_seq_len=64,
            vocab_size=256,
        )
    ).eval()


@torch.inference_mode()
@pytest.mark.parametrize("heads", [1, 4])
def test_static_decoder_matches_both_attention_allocations(heads):
    from climb.decode import Decoder

    torch.manual_seed(827)
    model = miniature_model(heads)
    ids = torch.randint(0, 255, (2, 24))
    decoder = Decoder(model, 2, 32, stops=())
    decoder.prefill(ids[:, :15].tolist())
    for p in range(15, 24):
        decoder.token.copy_(ids[:, p : p + 1])
        with decoder.use_cache():
            logits = decoder.step()
        expected = model(ids[:, : p + 1])[:, -1:]
        torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="two interleaved CUDA graphs")
@torch.inference_mode()
def test_graphs_use_separate_models_and_equal_histories():
    from climb.cache_bench import prefill, timed, warmup
    from climb.decode import Decoder

    torch.manual_seed(71)
    ids = torch.randint(0, 255, (4, 40), device="cuda")
    forced = ids[:, 16:].t().contiguous().unsqueeze(-1).unbind(0)
    caches = {}
    for heads in (1, 4):
        model = miniature_model(heads).cuda().bfloat16()
        d = Decoder(model, 4, 40, stops=())
        prefill(model, ids, 16, {heads: d})
        logits = warmup(d, forced[:8])
        assert d.cursor.item() == 24 and torch.isfinite(logits).all()
        caches[heads] = d
    for i, order in enumerate(((1, 4), (4, 1))):
        for heads in order:
            d = caches[heads]
            assert timed(d, forced[8 + 8 * i : 16 + 8 * i]) > 0
            assert d.cursor.item() == 32 + 8 * i
    assert len({d.slots[0][0].data_ptr() for d in caches.values()}) == 2
