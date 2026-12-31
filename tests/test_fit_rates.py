import math
import pytest
import torch

from climb.fit_rates import displacement, normalized
from climb.fit import learning_rate


def example():
    emb = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    return {
        "tok_emb.weight": emb,
        "lm_head.weight": emb,
        "layers.0.attn.proj.weight": torch.tensor([[3.0, 4.0]]),
        "layers.0.mlp.gate.weight": torch.tensor([[1.0, 1.0, 1.0]]),
        "norm.weight": torch.tensor([1.0, 2.0]),
        "layers.0.attn.v_lambda": torch.tensor(3.0),
    }


def test_rms_over_elements_including_scalars_and_tied_embedding_once():
    p, q = example(), example()
    q["tok_emb.weight"].add_(1.0)
    q["layers.0.attn.proj.weight"].mul_(3.0)
    q["norm.weight"].zero_()
    v = displacement(p, q)
    assert v["embedding_n"] == 4
    assert v["embedding_before"] == pytest.approx(math.sqrt(30 / 4))
    assert v["embedding_change"] == 1
    assert v["attention_relative"] == pytest.approx(2.0)
    assert v["mlp_relative"] == 0
    assert v["other_n"] == 3
    assert v["other_relative"] == pytest.approx(math.sqrt(5 / 14))


def test_rms_rejects_missing_or_misaligned_parameters():
    for name, change in [
        ("lm_head.weight", torch.zeros(2, 2)),
        ("layers.0.attn.proj.weight", torch.zeros(2, 1)),
        ("norm.weight", torch.tensor([math.inf, 0.0])),
    ]:
        with pytest.raises(ValueError):
            displacement(example(), dict(example(), **{name: change}))
    q = example()
    q.pop("norm.weight")
    with pytest.raises(ValueError):
        displacement(example(), q)


def test_schedule_comparison_only_changes_the_scale():
    def schedule(rate):
        return [
            {"optim/lr": learning_rate(i, 75, rate), "progress/step": i, "progress/tokens": 17 * i}
            for i in range(1, 76)
        ]

    for rate in (0.0002 / 3, 0.0002, 0.0006):
        v = schedule(rate)
        assert normalized(v, rate) == schedule(0.0002)
        assert v == schedule(rate)
        for k in ("optim/lr", "progress/step"):
            with pytest.raises(ValueError):
                normalized([dict(v[0], **{k: v[0][k] + 0.001})] + v[1:], rate)


def test_report_requires_same_order_and_displacement_identities(tmp_path, monkeypatch):
    import json
    from climb import report
    from climb.fit_rates import MODELS, GROUPS

    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.lesson_records("fit_rates") == []
    rows = []
    for name, (parent, peak) in MODELS.items():
        folder = tmp_path / "runs" / name
        folder.mkdir(parents=True)
        saved = dict(checkpoint_sha256=name, source=dict(sha256=parent, source=parent))
        (folder / "complete.json").write_text(json.dumps(saved))
        r = dict(
            name=name,
            parent=parent,
            source_sha256=parent,
            sha256=name,
            lr=peak,
            before=2.0,
            text=3.0,
            perplexity_ratio=math.e,
            order="identical",
        )
        for g, n in zip(GROUPS, (16416768, 13189120, 43253760, 44051), strict=True):
            r[g + "_n"] = n
            r[g + "_before"] = 5.0
            r[g + "_change"] = 1.0
            r[g + "_relative"] = 0.2
        rows.append(r)
    f = tmp_path / "audit" / "fit_rates.json"
    f.parent.mkdir()
    f.write_text(json.dumps(rows))
    assert report.lesson_records("fit_rates") == rows
    for k, v in [
        ("order", "other"),
        ("lr", 0.07),
        ("attention_n", 1),
        ("mlp_before", 3),
        ("other_relative", 0.01),
        ("text", 2),
    ]:
        f.write_text(json.dumps([dict(rows[0], **{k: v})] + rows[1:]))
        with pytest.raises(ValueError):
            report.lesson_records("fit_rates")


def test_figure_keeps_absolute_rates_and_shows_all_four_rows(tmp_path):
    from xml.etree import ElementTree as ET
    from climb.figures import movement_chart
    from climb.fit_rates import MODELS

    path = tmp_path / "movement.svg"
    movement_chart({}, tmp_path)
    assert not path.exists()
    rows = [
        dict(
            name=k,
            lr=v[1],
            attention_relative=0.301,
            mlp_relative=0.191,
            perplexity_ratio=1.357,
            gsm=0.25,
            proxy=0.125,
        )
        for k, v in MODELS.items()
    ]
    with pytest.raises(ValueError, match="four"):
        movement_chart(dict(fit_rates=rows[:3]), tmp_path)
    movement_chart(dict(fit_rates=rows[::-1]), tmp_path)
    labels = [t.text for t in ET.parse(path).findall(".//{*}text")]
    assert labels.count("30.1%") == 4 and labels.count("19.1%") == 4
    assert labels.count("1.36×") == 4 and labels.count("128") == 8
    assert labels.count("0.0002") == 2 and "0.0006" in labels and "0.000067" in labels
