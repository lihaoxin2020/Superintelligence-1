from collections import Counter

import pytest

from climb.decimal_pairs import NAMES, select, validate, scan_rows
from climb.fetch import digest
from climb.runtime import write_json


def test_exact_difficulty_and_source_mix_with_duplicate_and_used_templates():
    decimals = [
        (1, 0, 1, b"old"),
        (1, 1, 2, b"new"),
        (1, 2, 3, b"third"),
        (1, 3, 2, b"new"),
        (2, 0, 1, b"unused"),
    ]
    integers = [
        (1, 4, 1, b"new"),
        (1, 5, 2, b"whole"),
        (1, 6, 3, b"third control"),
        (2, 7, 2, b"unmatched"),
    ]
    chosen = select(decimals, integers, {b"old"})
    assert chosen == {
        (1, 1): ("decimal", 2, b"new"),
        (1, 2): ("decimal", 3, b"third"),
        (1, 5): ("integer", 2, b"whole"),
        (1, 6): ("integer", 3, b"third control"),
    }
    subset = select(decimals, integers, {b"old"}, 1)
    assert len(subset) == 2 and all(chosen[k] == v for k, v in subset.items())
    assert len({(i, v[1]) for (i, _), v in subset.items()}) == 1
    assert subset == select(iter(decimals), iter(integers), {b"old"}, 1)
    with pytest.raises(ValueError, match="no pairs"):
        select(decimals, [], set())
    with pytest.raises(ValueError, match="repeated row"):
        select([(1, 1, 1, b"x")], [(1, 1, 1, b"y")], set())


def test_category_totals_reject_unequal_shard_or_operation_count():
    a = Counter({("a", 1): 6, ("b", 2): 7, ("c", 2): 3})
    b = Counter({("a", 1): 6, ("b", 2): 6, ("c", 2): 4})
    c = Counter({("a", 2): 6, ("b", 2): 7, ("c", 2): 3})
    assert validate({"decimal": a, "integer": a.copy()}, 16) == {"1": 6, "2": 10}
    for ref, t in ((b, 16), (c, 16), (a, 15)):
        with pytest.raises(ValueError):
            validate({"decimal": a, "integer": ref}, t)
    assert len({k for names in NAMES.values() for k in names}) == 4


def test_scan_checks_provenance_range_and_frequency(tmp_path):
    path = tmp_path / "data.parquet"
    path.write_bytes(b"test")
    scan = tmp_path / "data.tsv"
    record = "1\t2\t" + "ab" * 16 + "\n"
    scan.write_text(record)

    def meta(freq=1):
        write_json(
            scan.with_suffix(".json"),
            dict(rows=3, sha256=digest(scan), source=digest(path), eligible={"2": freq}),
        )

    def read():
        return list(scan_rows(tmp_path, [path], [digest(path)]))

    meta()
    assert read() == [(0, 1, 2, bytes.fromhex("ab" * 16))]
    scan.write_text(record * 2)
    with pytest.raises(ValueError, match="checksum"):
        read()
    meta(2)
    with pytest.raises(ValueError, match="row in scan"):
        read()
    scan.write_text(record)
    meta(2)
    with pytest.raises(ValueError, match="totals"):
        read()
