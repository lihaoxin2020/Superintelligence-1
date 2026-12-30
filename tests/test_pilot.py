"""Offline regression tests. No downloads, cloud writes, or CUDA required."""
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from climb.fetch import digest
from climb.mix import CURATED_MIX, DOCUMENT_MIX, pack, quotas
from climb.pretrain import step_batch
from climb.runtime import EOS, experiment_config, nparams
from model import Model
from train import build_optimizers, load_checkpoint, save_checkpoint


def test_published_architecture_and_optimizer_membership():
    with torch.device("meta"):
        cfg = experiment_config()
        model = Model(cfg)
        assert nparams(model) == 72_903_699
        assert model.tok_emb.weight is model.lm_head.weight
        assert cfg.micro_batch_size * cfg.grad_accum_steps * cfg.max_seq_len == 131072
        assert cfg.attn_res_blocks == 0
        assert cfg.total_tokens == 500_000_000
        groups = [g for opt in build_optimizers(model, cfg) for g in opt.param_groups]
        ids = [id(p) for group in groups for p in group["params"]]
        assert sorted(ids) == sorted(map(id, model.parameters()))


def test_fixed_quotas():
    q = [quotas(w, n) for w, n in zip(CURATED_MIX, [350_000_000, 150_000_000])]
    totals = {k: sum(p.get(k, 0) for p in q) for k in set().union(*q)}
    assert totals == dict(
        fineweb_dedup=180_000_000,
        finemath4=125_000_000,
        cosmo2=75_000_000,
        stackv2_edu=50_000_000,
        wiki=35_000_000,
        procedural=25_000_000,
        openmath2=10_000_000,
    )
    assert sum(quotas({"a": 3, "b": 5, "c": 2}, 37).values()) == 37


def test_batch_before_and_after_resume():
    x = np.arange(22, dtype="<u2")
    x[[6, 13, 20, 21]] = EOS
    steps = [step_batch(x, i, 16, 4, 2, "cpu") for i in (0, 16)]
    assert [s[2:] for s in steps] == [(16, 14), (5, 4)]
    for group in steps:
        assert group[0].shape == group[1].shape
    labels = torch.cat([y.flatten()[:n] for _, y, n, _ in steps])
    expected = torch.from_numpy(x[1:].astype(np.int64))
    expected[torch.from_numpy(x[:-1].astype(np.int64)) == EOS] = -100
    assert torch.equal(labels, expected)
    assert steps[-1][1].flatten()[5:].eq(-100).all()


def test_stream_deterministic_and_bounded(tmp_path):
    for i, source in enumerate(sorted(set().union(*DOCUMENT_MIX, *CURATED_MIX))):
        pool = tmp_path / "pools" / source
        pool.mkdir(parents=True)
        ids = np.tile([100 + i, 4, 5, 6, EOS], 200).astype("<u2")
        ids.tofile(pool / "ids.u16")
        (np.arange(201, dtype="<u8") * 5).tofile(pool / "offsets.u64")
        (np.arange(200, dtype="<u8") + i * 200).tofile(pool / "hash.u64")
        info = dict(sha256=digest(pool / "ids.u16"), documents=200, tokens=1000)
        (pool / "manifest.json").write_text(json.dumps(info))
    for recipe in ("baseline", "quota", "curated"):
        m = pack(recipe, 401, 101, tmp_path)
        assert m == pack(recipe, 401, 101, tmp_path)
        assert [sum(p["realized"].values()) for p in m["phases"]] == [280, 121]
        f = tmp_path / f"{recipe}-401-101" / "train.u16"
        assert f.stat().st_size == 804
        assert np.fromfile(f, dtype="<u2")[-2:].tolist() == [EOS, EOS]
    with pytest.raises(ValueError, match="exhausted"):
        pack("baseline", 500_000, 101, tmp_path)


def tiny():
    return experiment_config(
        vocab_size=128,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_layers=4,
        global_attention_every=2,
        sliding_window=4,
        max_seq_len=32,
    )


def test_document_isolation_and_shift_cache():
    torch.manual_seed(1)
    model = Model(tiny()).eval()
    x = torch.randint(1, 99, (2, 15))
    x[:, 5] = 100
    y = x.clone()
    y[:, :5] += 1
    torch.testing.assert_close(model(x, eos_token_id=100)[:, 6:], model(y, eos_token_id=100)[:, 6:])
    with torch.no_grad():
        expected = model(x)
        past = None
        outputs = []
        for t in range(x.shape[1]):
            pred, past = model(x[:, t : t + 1], past_key_values=past, use_cache=True)
            outputs.append(pred)
    torch.testing.assert_close(expected, torch.cat(outputs, dim=1), atol=2e-5, rtol=1e-4)


def test_checkpoint_resume_gives_same_next_step(tmp_path):
    torch.manual_seed(7)
    cfg = tiny()
    model = Model(cfg)
    opts = build_optimizers(model, cfg)

    def do(m, o):
        for opt in o:
            opt.zero_grad(set_to_none=True)
        seq = torch.randint(0, 100, (2, 12))
        loss = F.cross_entropy(m(seq[:, :-1]).flatten(0, 1), seq[:, 1:].flatten())
        loss.backward()
        for opt in o:
            opt.step()
        return loss.item()

    do(model, opts)
    dest = str(tmp_path / "latest.pt")
    save_checkpoint(dest, 1, 22, model, *opts, cfg)
    expected = do(model, opts)
    restored = Model(cfg)
    ropts = build_optimizers(restored, cfg)
    assert load_checkpoint(dest, restored, *ropts, torch.device("cpu")) == (1, 22)
    assert do(restored, ropts) == expected
    for a, b in zip(model.parameters(), restored.parameters()):
        assert torch.equal(a, b)
