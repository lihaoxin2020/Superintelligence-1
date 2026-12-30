import copy

import numpy as np
import pytest

from climb import verify_probes as probes
from climb.runtime import DEV, EOS


def test_recheck_shift_windows_and_eos_counts():
    width = probes.BLOCK * 68
    stream = np.zeros(2 * width + 1, dtype=np.uint16)
    stream[::519] = EOS
    setup = dict(boundary=width, cursor=0, positions_per_phase=probes.BLOCK * 64)
    starts = probes.sample_offsets(width, 0, len(stream) - 1)
    blocks = np.array(
        [
            [[30000.0, np.count_nonzero(stream[i : i + probes.BLOCK] != EOS)] for i in window]
            for window in starts
        ]
    )
    metrics = probes.summarize(blocks)
    data = dict(blocks=blocks.tolist(), offsets=[v.tolist() for v in starts], metrics=metrics)
    assert probes.frozen(data, setup, stream) == metrics
    data["blocks"][0][5][1] -= 1
    with pytest.raises(ValueError, match="label count"):
        probes.frozen(data, setup, stream)
    data["offsets"][1][0] += 1
    with pytest.raises(ValueError, match="windows"):
        probes.frozen(data, setup, stream)


def test_identical_samples_give_matching_phase_changes():
    setup = dict(cursor=1, boundary=2, data_hash="hash", positions_per_phase=10)
    data = dict(offsets=[[0, 1], [2, 3]], blocks=[[[18.0, 6], [12.0, 4]], [[8.0, 4], [12.0, 6]]])
    a = dict(name="one", setup=setup, record=data)
    b = copy.deepcopy(a)
    b["name"] = "two"
    for i, phase in enumerate(b["record"]["blocks"]):
        for row in phase:
            row[0] -= row[1] * (i + 1) * 0.25
    result = probes.compare(a, b, reps=100)
    assert result["results"]["phase2"]["delta"] == pytest.approx(-0.5)
    assert result["change_in_gap"]["low"] == pytest.approx(-0.25)
    b["record"]["offsets"][0][1] = 3
    with pytest.raises(ValueError, match="samples"):
        probes.compare(a, b)
    b["setup"]["data_hash"] = "different"
    with pytest.raises(ValueError, match="data_hash"):
        probes.compare(a, b)


def test_intervention_uses_original_loss(monkeypatch):
    monkeypatch.setattr(probes, "dev_ids", lambda: {"x": "hash"})
    cfg = dict(holdouts=probes.dev_ids(), modes=["no_lookup"])
    values = {k: dict(reference=2.0, candidate=2.1, delta=0.1) for k in (*DEV, "mean")}
    data = dict(**cfg, statistics={}, results={"no_lookup": values})
    parent = {f"val/{k}_loss": 2.0 for k in values}
    assert probes.intervention(data, cfg, parent)["no_lookup/mean_delta"] == 0.1
    values["mean"]["candidate"] = 2.2
    with pytest.raises(ValueError, match="incorrect loss"):
        probes.intervention(data, cfg, parent)
    values["mean"]["reference"] = 2.1
    with pytest.raises(ValueError, match="different original"):
        probes.intervention(data, cfg, parent)
