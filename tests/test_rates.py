import copy

import numpy as np
import pytest

from climb import rates


def blocks():
    # Unequal sizes. The tiny first block has no treatment effect.
    return [{d: [[4, 1], [v, 9]] for d in rates.DEV} for v in (40, 38, 36, 31)]


def test_matched_contrast_weighting():
    effects = rates.study(blocks(), reps=1000)
    estimates = {"adamw": -0.35, "muon": -0.55, "interaction": -0.3, "both_vs_low": -0.9}
    for k, effect in effects.items():
        for domain in (*rates.DEV, "mean"):
            obs = effect[domain]
            assert obs["delta"] == pytest.approx(estimates[k])
            assert obs["low"] < obs["delta"] < obs["high"]


def test_matched_contrast_invariant_to_common_loss():
    scores = blocks()
    shifted = copy.deepcopy(scores)
    for cell in shifted:
        for domain in cell:
            cell[domain][0][0] = 10000
    assert rates.study(scores, reps=100) == rates.study(shifted, reps=100)
    with pytest.raises(ValueError, match="four matched"):
        rates.study(scores[:-1])
    scores[-1]["wikitext"][-1][1] -= 1
    with pytest.raises(ValueError, match="different labels"):
        rates.study(scores)
    scores[-1]["wikitext"][-1] = [np.nan, 9]
    with pytest.raises(ValueError, match="invalid loss"):
        rates.study(scores)


def test_clip_counters_and_boundaries():
    v = np.ones(954)
    v[[0, 99, 100, 499, 500, 953]] = 1.1
    v[500] = 8
    result = rates.gradients(v, 1.0)
    assert (result["above_threshold"], result["above_after_warmup"], result["above_after_500"]) == (6, 4, 2)
    assert result["max_step"] == 501
    assert result["median_after_500"] == result["norm_median"] == 1
    assert result["norm_max"] == 8
    with pytest.raises(ValueError, match="gradient"):
        rates.gradients(v[:-1], 1.0)


def test_selection_includes_boundary_and_limits_effects_to_first_grid(monkeypatch):
    settings = dict(recipe="quota", seed=1337, data_hash="fixed")
    records = {}
    for i, (rate, cells) in enumerate(zip(rates.GRID, blocks())):
        name = str(i)
        nll, size = np.asarray(cells["wikitext"]).sum(axis=0)
        row = dict(name=name, mean_954=nll / size, **{d: nll / size for d in rates.DEV})
        records[name] = rate, settings, row
    records["boundary"] = (0.0012, 0.0096), settings, dict(name="boundary", mean_954=3.0)
    monkeypatch.setattr(rates, "pilot", records.__getitem__)
    monkeypatch.setattr(rates, "windows", lambda name: blocks()[int(name)])
    output = rates.analyze(list(reversed(records)))
    assert output["best"] == "boundary" and output["effects"]["interaction"]["mean"][
        "delta"
    ] == pytest.approx(-0.3)
    with pytest.raises(ValueError, match="duplicate"):
        rates.analyze([*records, "boundary"])
    with pytest.raises(ValueError, match="incomplete"):
        rates.analyze(["0", "1", "2", "boundary"])
    records["2"] = rates.GRID[2], dict(settings, data_hash="changed"), records["2"][2]
    with pytest.raises(ValueError, match="unmatched"):
        rates.analyze(records)


def test_rate_chart_and_last_partial_window(tmp_path):
    from xml.etree import ElementTree as ET

    from climb.figures import rates as figure
    from climb.report import gradient_blocks

    data = dict(rate_pilots=[], rate_gradients=[])
    for i, (a, m) in enumerate(rates.GRID):
        row = dict(name=f"run {i}", adamw=a, muon=m)
        row.update({f"mean_{j}": 4.8 - j / 500 - 0.05 * i for j in rates.STEPS})
        data["rate_pilots"].append(row)
        rows = [{"progress/step": j, "optim/grad_norm": (5 + i) / j**0.5} for j in range(1, 955)]
        blocks = gradient_blocks(rows, row["name"])
        assert len(blocks) == 39 and blocks[-1]["first"] == 951 and blocks[-1]["last"] == 954
        assert sum(x["above_threshold"] for x in blocks) == (5 + i) ** 2 - 1
        data["rate_gradients"].extend(blocks)
    figure(data, tmp_path)
    doc = ET.parse(tmp_path / "rates.svg")
    assert len(doc.findall(".//{*}circle")) == 16
    assert all(
        0 <= float(c.get("cx")) <= 1080 and 230 <= float(c.get("cy")) <= 510
        for c in doc.findall(".//{*}circle")
    )
    with pytest.raises(ValueError, match="history"):
        gradient_blocks(rows[:-1], "run")
    data["rate_gradients"].pop()
    with pytest.raises(ValueError, match="blocks"):
        figure(data, tmp_path)
