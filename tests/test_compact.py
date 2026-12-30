import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from climb.compact import CompactDecoder, slots, transfer, widths
from climb.kv_kernel import TrialDecoder
from climb.runtime import experiment_config
from model import Model


def test_replayed_widths_count_all_slots_until_the_next_check():
    assert widths(512, 32) == [512, 256, 128, 64, 32]
    assert slots([1, 7, 8, 16, 17, 22, 32, 33], 2) == (8 + 4 + 2) * 16
    assert slots([1, 7, 8, 16, 17, 22, 32, 33], 4) == (8 + 4 + 4) * 16
    assert slots([1, 7, 8, 16, 17, 22, 32, 33], 8) == 8 * 48
    assert slots([1] * 8, 1) == 8 * 16
    assert slots([320, 1, 1, 1], 1) == 4 * 16 + 304
    for b, m in ((5, 1), (16, 3), (2, 4), (1, 0)):
        with pytest.raises(ValueError):
            widths(b, m)


def fake(n, fp8):
    cursor = torch.tensor([17])
    state = SimpleNamespace(cursor=cursor, batch=n, capacity=64, fp8=fp8)
    for field in ("first", "positions", "previous", "done", "token"):
        setattr(state, field, torch.arange(n)[:, None] + 10)
    state.slots = []
    for i in range(2):
        payload = tuple(
            torch.arange(n * 2 * 64 * 64)
            .reshape(n, 2, 64, 64)
            .add(i * 5 + j)
            .to(torch.uint8)
            .view(torch.float8_e4m3fn)
            if fp8
            else torch.randn(n, 2, 64, 64, dtype=torch.bfloat16)
            for j in range(2)
        )
        scales = tuple(torch.randn(n, 2, 64, dtype=torch.bfloat16) for _ in range(2)) if fp8 else ()
        state.slots.append(SimpleNamespace(payload=payload, scales=scales))
    return state


@pytest.mark.parametrize("fp8", [False, True])
def test_gather_preserves_all_payload_bytes_metadata_and_scales(fp8):
    a, b = fake(8, fp8), fake(4, fp8)
    b.cursor.fill_(1)
    order = torch.tensor([7, 0, 6, 3])
    transfer(a, b, order)
    assert b.cursor.item() == 17
    for field in ("first", "positions", "previous", "done", "token"):
        assert torch.equal(getattr(b, field), getattr(a, field)[order])
    for src, dst in zip(a.slots, b.slots, strict=True):
        for x, y in zip(src.payload + src.scales, dst.payload + dst.scales, strict=True):
            assert torch.equal(y.view(torch.uint8), x.view(torch.uint8)[order])
    with pytest.raises(ValueError):
        transfer(a, b, order[:2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compaction")
@pytest.mark.parametrize("fp8", [False, True])
def test_real_greedy_samples_match_the_original_order_after_multiple_shrinks(fp8):
    torch.manual_seed(190)
    cfg = experiment_config(
        vocab_size=128,
        d_model=512,
        d_ff=512,
        n_heads=8,
        n_kv_heads=2,
        n_layers=2,
        sliding_window=32,
        max_seq_len=128,
    )
    model = Model(cfg).eval().requires_grad_(False).cuda().bfloat16()
    opts = dict(fp8=fp8, graph=True, stops=(17, 37, 89))
    compact = CompactDecoder(model, 16, 112, minimum=2, **opts)
    full = TrialDecoder(copy.deepcopy(model), 16, 112, **opts)
    rng = np.random.default_rng(123)
    for _ in range(2):
        prompts = [rng.integers(0, 128, size=int(rng.integers(4, 13))).tolist() for _ in range(16)]
        expected = full.generate(prompts, 96, include_stop=True)
        outputs = compact.generate(prompts, 96, include_stop=True)
        assert outputs == expected
        assert compact.last_slots == slots(list(map(len, expected)), 2)
        lengths = torch.tensor([7, 3, 9, 31, 2, 41, 12, 10, 38, 16, 1, 7, 55, 25, 72, 6], device="cuda")
        g = torch.arange(96, device="cuda")[:, None]
        fixed = (g + torch.arange(16, device="cuda")[None, :]) % 16
        fixed = torch.where(g + 1 == lengths, 17, fixed)
        result = compact.generate(prompts, 96, include_stop=True, replay=(fixed, lengths))
        assert result == [row[:n] for row, n in zip(fixed.T.tolist(), lengths.tolist(), strict=True)]
        assert compact.last_slots == slots(lengths.tolist(), 2)
        assert compact.last_slots < 16 * 72 + 16 * 8
    assert compact.decoders[2].graph is not None


def test_orders_balance_preceding_formats_and_validate_the_measurement():
    from collections import Counter
    from climb.compact_bench import order, CASES, stats

    orders = [order(i) for i in range(4)]
    assert all(set(o) == set(CASES) for o in orders)
    assert all(set(o) == set(CASES) for o in zip(*orders, strict=True))
    counts = Counter((a, b) for r in orders for a, b in zip(r, r[1:]))
    assert len(counts) == 12 and set(counts.values()) == {1}
    data = [(None, None, None, [1] * 400 + [32] * 112)] * 8
    rows = []
    for i, row_order in enumerate(orders):
        r = {"replay/step": i + 1, "replay/tokens": 400 + 112 * 32}
        for j, key in enumerate(row_order):
            compact = key.endswith("shrink")
            r[key + "/order"] = j + 1
            r[key + "/slots"] = 16 * (512 + (128 if compact else 512))
            r[key + "/seconds"] = 1 if compact else 2
        rows.append(r)
    result = stats(rows, data)
    assert result["fp8/wins"] == 4 and result["bf16/gain"] == 1
    assert result["fixed/fp8_gain"] == 0 and result["shrink/fp8_gain"] == 0
    rows[-1]["bf16_fixed/slots"] -= 1
    with pytest.raises(ValueError):
        stats(rows, data)
