import hashlib
import os

import pytest

from climb.fetch import digest


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="POSIX cache hints")
@pytest.mark.parametrize("unsupported", [False, True])
def test_one_pass_audit_fingerprint_includes_partial_tail(tmp_path, monkeypatch, unsupported):
    calls = []

    def advise(fd, start, count, hint):
        calls.append((start, count, hint))
        if unsupported:
            raise OSError("unsupported")

    stream = tmp_path / "sparse"
    with stream.open("wb") as out:
        out.write(b"first")
        out.seek((64 << 20) + 17)
        out.write(b"last")
    with stream.open("rb") as src:
        expected = hashlib.file_digest(src, "sha256").hexdigest()
    monkeypatch.setattr(os, "posix_fadvise", advise)
    assert digest(stream) == expected
    assert not calls
    assert digest(stream, release=True) == expected
    assert calls == [(i << 20, 32 << 20, os.POSIX_FADV_DONTNEED) for i in (0, 32)]
