import pytest
import torch
from torch.nn import functional as F

from climb.choices import (
    collate,
    example,
    log_likelihoods,
    selected_logits,
    split_for,
    task_metrics,
    tokenize_option,
)
from climb.runtime import experiment_config
from model import Model


def test_scoring_values_and_gradients_match_full_head():
    torch.manual_seed(9)
    cfg = experiment_config(
        vocab_size=128,
        d_model=32,
        d_ff=64,
        n_heads=4,
        n_kv_heads=2,
        n_layers=3,
        sliding_window=4,
        max_seq_len=32,
    )
    model = Model(cfg).eval()
    batch = [([1, 14, 78, 22, 45, 22, 15, 28], 3, 0, 0), ([3, 4, 5], 1, 0, 1), ([6, 7, 8, 9], 2, 1, 0)]
    ids, row, col, labels = collate(batch, "cpu")
    predictions = selected_logits(model, ids, row, col)
    torch.testing.assert_close(predictions, model(ids)[row, col])
    expected = []
    for seq, n, *_ in batch:
        x = torch.tensor([seq[:-1]])
        logits = model(x)[0, -n:]
        expected.append(-F.cross_entropy(logits, torch.tensor(seq[-n:]), reduction="sum"))
    values = log_likelihoods(model, batch)
    torch.testing.assert_close(torch.stack(expected), values)
    (g1,) = torch.autograd.grad(sum(expected), model.lm_head.weight)
    (g2,) = torch.autograd.grad(values.sum(), model.lm_head.weight)
    torch.testing.assert_close(g1, g2, rtol=1e-4, atol=1e-5)
    assert not model.lm_head._forward_pre_hooks


def test_formats_and_splits():
    arc = example(
        "arc_easy", dict(question="What?", choices=dict(label=["1", "2"], text=["a", "b"]), answerKey="2")
    )
    assert arc.label == 1 and arc.contexts == ["Question: What?\nAnswer:"] * 2
    w = example("winogrande", dict(sentence="A _ came in.", option1="cat", option2="dog", answer="1"))
    assert w.contexts == ["A cat", "A dog"] and w.endings == ["came in."] * 2
    h = example(
        "hellaswag",
        dict(
            activity_label="Swim",
            ctx_a="A man turns.",
            ctx_b="he",
            endings=["[title] runs", "walks"],
            label="0",
        ),
    )
    assert h.contexts[0] == "Swim: A man turns. He"
    assert split_for("arc_easy", "dev") == "validation"
    assert split_for("arc_challenge", "test") == "test"
    assert split_for("sciq", "test") == "test"
    assert split_for("piqa", "test") == "validation"
    stats = task_metrics("winogrande", [{"acc": 1}, {"acc": 0}])
    assert stats["winogrande/acc"] == 0.5
    assert stats["winogrande/acc_se"] == 0.5
    assert "winogrande/acc_norm" not in stats


def test_joint_encoding_and_truncation():
    class Fake:
        def encode(self, text, add_special_tokens=False):
            self.ids = [ord(c) for c in text]
            return self

    tok = Fake()
    seq, n = tokenize_option(tok, "Long context", "yes", 6)
    assert seq == list(map(ord, "ext yes"))
    assert n == 4
    with pytest.raises(ValueError, match="exceeds"):
        tokenize_option(tok, "Start", "abcdef", 4)


def test_prompt_scan_crosses_chunks_and_counts_each_item_once():
    import ahocorasick
    import numpy as np

    from climb.audit import exact_hits

    a = ahocorasick.Automaton()
    a.add_word("abc", [("example", "validation", 1, 3), ("example", "validation", 2, 3)])
    a.add_word("cde", [("example", "test", 3, 3)])
    a.make_automaton()
    buf = np.asarray(list(map(ord, "00abcde00abc")), dtype="<u2")
    hits = exact_hits(buf, a, 3, block=3)
    assert sorted(h[2] for h in hits) == [1, 2, 3]
