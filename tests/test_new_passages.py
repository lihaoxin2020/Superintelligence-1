import shutil
import subprocess

import numpy as np
import pytest

from climb.new_passages import EOS, lookup
from climb.spans import compile_scanner


@pytest.mark.skipif(not shutil.which("g++"), reason="g++ required for the passage scanner")
def test_matched_vs_missing_windows(tmp_path):
    binary = tmp_path / "ex"
    compile_scanner(binary)
    path = tmp_path / "data"
    tokens = np.full(2**20 + 12, 6, dtype="<u2")
    tokens[:7] = [8, 1, 2, 3, EOS, 4, 5]
    tokens[2**20 - 2 : 2**20 + 2] = [4, 7, 8, 1]
    tokens[-4:] = [9, 8, 7, EOS]
    tokens.tofile(path)
    q = np.array([[1, 2, 3], [1, 2, 3], [2, 3, 4], [4, 7, 8], [9, 8, 7], [9, 8, 6], [6, 6, 6]], dtype="<u2")
    assert lookup(binary, path, q, tmp_path).tolist() == [True, True, False, True, True, False, True]
    # The original strict API still catches an unexpectedly missing sample.
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run(
            [
                str(binary),
                "--first",
                str(tmp_path / "passages.u16"),
                str(path),
                "3",
                str(tmp_path / "must_not_exist"),
            ],
            check=True,
            capture_output=True,
        )
    q[0, 2] = EOS
    with pytest.raises(ValueError, match="bad samples"):
        lookup(binary, path, q, tmp_path)
