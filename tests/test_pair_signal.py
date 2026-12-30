import numpy as np
import pytest
import torch

from climb.architecture import PairLookup
from climb.pair_signal import describe, magnitudes
from climb.runtime import EOS


def test_feature_magnitude_resets_at_all_boundaries():
    x = np.array([1, 2, EOS, 1, 1, 2, 3, 4], dtype=np.uint16)
    groups = np.array([0, 1, -1, 0, 0, 3, 2, 2])
    table = PairLookup(4)
    embed = torch.ones(EOS + 1, 4)
    original = magnitudes(x, embed, table, seq=4)
    assert describe(original, groups)["all_pairs"]["median"] == 0
    with torch.no_grad():
        table.emb_a.weight.fill_(1.0)
        table.emb_b.weight.fill_(1.0)
        table.proj.weight.fill_(1 / 64)
    values = magnitudes(x, embed, table, seq=4)
    report = describe(values, groups)
    assert values[0, 1] == values[3, 1] == values[4, 1] == 0
    assert report["all_pairs"]["positions"] == 4
    assert report["all_pairs"]["rms_ratio"] == 0.5
    assert report["unseen"]["median"] == 0.5
    assert report["1_to_9"]["positions"] == 2
    values[4, 1] = 1
    with pytest.raises(ValueError, match="boundary"):
        describe(values, groups)
    with pytest.raises(ValueError, match="misaligned"):
        describe(values[1:], groups)
