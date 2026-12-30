import shutil

import numpy as np
import pytest

from climb.spans import EOS, compile_scanner, scan


def brute(dev, train, width):
    seen = {tuple(train[i : i + width]) for i in range(len(train) - width + 1)}
    out = np.zeros(len(dev), dtype=bool)
    for i in range(len(dev) - width + 1):
        row = tuple(dev[i : i + width])
        if EOS not in row and row in seen:
            out[i : i + width] = True
    return out


@pytest.mark.skipif(shutil.which("g++") is None, reason="optional native scanner")
def test_scanner_matches_brute_force_with_repetition_and_boundaries(tmp_path):
    binary = tmp_path / "scanner"
    train, dev, mask = (tmp_path / k for k in ("train.u16", "dev.u16", "mask"))
    compile_scanner(binary)
    rng = np.random.default_rng(1775)
    for vocab in ([0, 1, 2, 3, EOS], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]):
        a = rng.choice(vocab, 5000).astype("<u2")
        b = rng.choice(vocab, 7000).astype("<u2")
        for start in (0, 101, 140, 289, 3251):
            a[start : start + 129] = b[-129:]
        a[3500:3512] = [1, EOS, 1, EOS, 3, 0, 1, 2, 3, 3, EOS, 1]
        b[250:262] = a[3500:3512]
        a.tofile(dev)
        b.tofile(train)
        for width in (1, 2, 4, 8, 16, 32, 64, 96, 128):
            out = scan(binary, dev, train, width, mask)
            assert np.array_equal(brute(a, b, width), out)
    dev.write_bytes(b"bad")
    import subprocess

    with pytest.raises(subprocess.CalledProcessError):
        scan(binary, dev, train, 8, mask)


def test_filter_aligns_coverage_to_target():
    from climb.sensitivity import blocks, BLOCK

    dev = np.full(BLOCK + 1, 7, dtype="<u2")
    dev[14] = EOS
    mask = np.zeros_like(dev, dtype=bool)
    mask[17] = True
    loss = np.ones(BLOCK, dtype=np.float32)
    loss[14] = 23
    loss[16] = 17
    loss[17] = 2
    summary = blocks(loss, dev, mask)
    assert summary.tolist() == [[BLOCK - 1, BLOCK - 2]]
