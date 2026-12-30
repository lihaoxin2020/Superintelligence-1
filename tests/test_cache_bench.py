import numpy as np
import pytest
import torch

from climb.cache_bench import (
    MODES,
    PAIRS,
    distribution,
    offsets,
    prefill,
    schedule,
    summarize,
)
from climb.decode import Decoder
from climb.runtime import EOS, experiment_config
from model import Model


def test_offsets_do_not_mix_documents():
    stream = np.array([3, 3, 3, EOS, EOS, 7, EOS, 9, 9, 9, 9, EOS, 1, 1, 1, EOS, EOS])
    got = offsets(stream, 3, 3)
    assert np.array_equal(got, offsets(stream, 3, 3))
    assert sorted(stream[got]) == [1, 3, 9]
    for i in got:
        assert np.all(stream[i : i + 3] == stream[i])
    with pytest.raises(ValueError, match="eligible"):
        offsets(stream, 4, 3)


def test_balanced_time_order_and_complete_summary():
    order = schedule(9)
    for k in MODES:
        assert sorted(block.index(k) for block in order) == [0] * 3 + [1] * 3 + [2] * 3
    with pytest.raises(ValueError):
        schedule(7)
    cfg = dict(
        batch=128,
        rounds=9,
        steps=16,
        capacity=512,
        order=order,
        cache_bytes=dict(torch=640 * 2**20, bf16=640 * 2**20, fp8=330 * 2**20),
    )
    rows = []
    for i, methods in enumerate(order, 1):
        row = {
            "round": i,
            "context": 512 - (9 - i) * 16,
            "progress/tokens": 2048 * i,
            "experiment/peak_gib": 5.75,
        }
        for mode, sec in zip(MODES, (0.3, 0.25, 0.2), strict=True):
            row.update(
                {mode + "/seconds": sec, mode + "/tps": 2048 / sec, "order/" + mode: methods.index(mode)}
            )
        for a, b in PAIRS:
            key = f"{b}_vs_{a}/"
            row.update({key + "kl": 0.003, key + "top1": 124})
        rows.append(row)
    metrics = summarize(rows, cfg)
    assert metrics["fp8_vs_bf16/speedup"] == pytest.approx(0.25)
    assert metrics["fp8_vs_torch/speedup"] == pytest.approx(0.50)
    assert metrics["bf16_vs_torch/faster_blocks"] == 9
    assert metrics["fp8_vs_bf16/mean_kl"] == pytest.approx(0.003)
    assert metrics["fp8_vs_torch/agreement"] == 124 / 128
    rows[1]["context"] += 1
    with pytest.raises(ValueError, match="cursor"):
        summarize(rows, cfg)


def test_logit_distribution_orientation():
    p = torch.tensor([[[0.8, 0.2]], [[0.9, 0.1]]])
    q = torch.tensor([[[0.6, 0.4]], [[0.2, 0.8]]])
    d = distribution(p.log(), q.log())
    assert d["top1"] == 1
    assert d["kl"] == pytest.approx((p * (p / q).log()).sum().item() / 2)


@torch.inference_mode()
def test_shared_prefill_with_partial_final_block():
    torch.manual_seed(18)
    cfg = experiment_config(
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_model=64,
        d_ff=128,
        max_seq_len=32,
        vocab_size=128,
        sliding_window=4,
        global_attention_every=2,
    )
    m = Model(cfg).eval()
    ids = torch.randint(0, 128, (11, 13))
    a, b = Decoder(m, 11, 32), Decoder(m, 11, 32)
    prefill(m, ids, 12, {"torch": a, "other": b})
    with a.use_cache():
        a.token.copy_(ids[:, -1:])
        out = a.step()
    torch.testing.assert_close(out, m(ids)[:, -1:], rtol=1e-4, atol=5e-6)
    assert b.cursor.item() == 12
    assert a.cursor.item() == 13


def test_report_counts_positions_separately_from_distributions(tmp_path, monkeypatch):
    import json

    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    folder = tmp_path / "audit" / "decode"
    folder.mkdir(parents=True)
    cfg = dict(
        batch=128,
        capacity=512,
        prefix=352,
        warmup=16,
        seed=13841,
        steps=16,
        rounds=9,
        parent={"sha256": "model"},
        input_hashes={"subset": "subset"},
    )
    result = {"config": cfg, "name": "example", "url": "", "summary": {"bf16/cache_mib": 640}}
    path = folder / "example-online.json"
    path.write_text(json.dumps(dict(**result, matched=8)))
    with pytest.raises(ValueError, match="incomplete"):
        report.decode_records()
    path.write_text(json.dumps(dict(**result, matched=9)))
    (record,) = report.decode_records()
    assert record["positions"] == 18432 and record["compared"] == 1152
    assert record["bf16/cache_mib"] == 640
    assert record["model_sha256"] == "model" and record["subset_sha256"] == "subset"


def test_replicate_seed_changes_both_histories_and_order():
    stream = np.tile(np.array([1, 2, 3, EOS]), 1000)
    original, second = 13841, 38345
    assert np.array_equal(offsets(stream, 32, 2), offsets(stream, 32, 2, original))
    assert not np.array_equal(offsets(stream, 32, 2), offsets(stream, 32, 2, second))
    assert schedule(9) == schedule(9, original) != schedule(9, second)
    for key in MODES:
        assert sorted(block.index(key) for block in schedule(9, second)) == [0] * 3 + [1] * 3 + [2] * 3


def test_pooled_rate_uses_elapsed_seconds():
    from climb.report import pooled_decode

    def sample(seed, rate):
        item = dict(
            seed=seed,
            capacity=512,
            batch=128,
            prefix=352,
            steps=16,
            rounds=9,
            warmup=16,
            model_sha256="weights",
            gpu="4090",
            runtime="pytorch",
            format="fp8",
            scaling="vector",
            positions=18432,
            compared=1152,
        )
        for mode in MODES:
            item[mode + "/aggregate_tps"] = rate if mode == "fp8" else 3000
            item[mode + "/cache_mib"] = 330 if mode == "fp8" else 640
        item["fp8_vs_bf16/faster_blocks"] = 7
        item["fp8_vs_bf16/mean_kl"] = 0.001
        item["fp8_vs_bf16/agreement"] = 0.97
        return item

    a, b = sample(1, 3000), sample(2, 6000)
    (summary,) = pooled_decode([a, b])
    assert summary["positions"] == 36864 and summary["compared"] == 2304
    assert summary["fp8_tps"] == pytest.approx(4000)
    assert summary["speedup"] == pytest.approx(1 / 3)
    assert summary["wins"] == 14 and summary["blocks"] == 18
    assert not pooled_decode([a, a])
    b["fp8/cache_mib"] = 640
    with pytest.raises(ValueError, match="storage"):
        pooled_decode([a, b])
