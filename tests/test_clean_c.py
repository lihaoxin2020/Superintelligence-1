import numpy as np
import pytest
from climb.clean_c import replace_one
from climb.mix import EOS


def test_replacement_retains_every_boundary_and_other_document(tmp_path):
    src = np.array([29, EOS, 1, 2, 3, EOS, 16, 23, EOS, EOS], dtype="<u2")
    path = tmp_path / "stream"
    src.tofile(path)
    after = np.array([5, 6, 7, 8, 9, EOS], dtype="<u2")
    replace_one(path, 2, src[2:6], after)
    assert np.fromfile(path, dtype="<u2").tolist() == [29, EOS, 5, 6, 7, EOS, 16, 23, EOS, EOS]
    with pytest.raises(ValueError, match="split"):
        replace_one(path, 3, src[3:6], after)
    with pytest.raises(ValueError, match="parent"):
        replace_one(path, 2, src[2:6], after)
    with pytest.raises(ValueError, match="length"):
        replace_one(path, 2, src[2:6], after[-2:])
