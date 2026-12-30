import shutil

import numpy as np
import pytest

from climb.repetition import (
    EOS,
    boundaries,
    compile_scanner,
    draw,
    first_positions,
    recover,
    summarize,
    wilson,
)


def test_all_valid_starts_across_empty_and_short_documents():
    stream = np.array([1, 2, 3, EOS, EOS, 4, 5, EOS, 6, 7, 8, 9, EOS, EOS])
    edges = boundaries(stream)
    assert edges.tolist() == [0, 4, 5, 8, 13]
    count, starts, docs = draw(edges, 3, 3)
    assert count == 3 and starts.tolist() == [0, 8, 9] and docs.tolist() == [0, 3, 3]
    with pytest.raises(ValueError, match="too few"):
        draw(edges, 4, 2)
    with pytest.raises(ValueError, match="end markers"):
        boundaries(stream[:-1])


def test_recover_quota_sources_checks_realized_tokens():
    edges = np.array([0, 3, 6, 9, 12])
    phase = dict(weights={"a": 1, "b": 1}, documents={"a": 1, "b": 1}, realized={"a": 3, "b": 3}, tokens=6)
    meta = dict(
        mode="token",
        seed=1,
        phases=[phase, phase],
        pools={k: dict(documents=5, tokens=15) for k in ("a", "b")},
    )
    assert recover(meta, edges).tolist() == ["b", "a", "a", "b"]
    with pytest.raises(ValueError, match="document draws"):
        recover(meta, np.array([0, 2, 6, 9, 12]))
    with pytest.raises(ValueError, match="source positions"):
        recover(meta, np.array([0, 4, 6, 9, 12]))


def test_same_document_precedes_different_source():
    groups, pairs = summarize(
        np.array([0, 9, 17, 26]),
        np.array(["a", "a", "b"]),
        np.array([0, 3, 10, 19]),
        np.array([0, 0, 1, 2]),
        np.array([0, 0, 0, 0]),
    )
    assert groups["all"]["within_document"] == 1
    assert groups["all"]["same_source"] == groups["all"]["other_source"] == 1
    assert groups["all"]["share"] == 0.5
    assert groups["b"]["share"] == 1
    assert pairs == [{"first": "a", "later": "b", "n": 1}]
    assert wilson(0.5, 10) == pytest.approx((0.23659309, 0.76340691))


@pytest.mark.skipif(shutil.which("g++") is None, reason="optional native scanner")
def test_first_positions_on_every_start_and_across_read_boundary(tmp_path):
    binary = tmp_path / "scanner"
    path = tmp_path / "train.u16"
    compile_scanner(binary)
    rng = np.random.default_rng(301)
    stream = rng.choice([0, 1, 2, 3, 4, EOS], size=800).astype("<u2")
    stream[-2:] = EOS
    stream.tofile(path)
    edges = boundaries(stream)
    for width in [1, 2, 3, 6, 9]:
        truth = {}
        for i in range(len(stream) - width + 1):
            ids = tuple(stream[i : i + width])
            if EOS not in ids:
                truth[i] = next((j for j in truth if tuple(stream[j : j + width]) == ids), i)
        _, starts, _ = draw(edges, width, len(truth))
        got = first_positions(binary, path, stream, starts, width, tmp_path)
        assert got.tolist() == list(truth.values())
    boundary = 2**20
    stream = np.zeros(boundary + 4096, dtype="<u2")
    offset = boundary - 47
    stream[offset : offset + 256] = np.arange(1, 257)
    stream[-256:] = stream[offset : offset + 256]
    stream.tofile(path)
    starts = np.array([offset, len(stream) - 256])
    assert first_positions(binary, path, stream, starts, 256, tmp_path).tolist() == [offset, offset]


def test_report_checks_sources_and_stream_hash(tmp_path, monkeypatch):
    import json

    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    folder = tmp_path / "audit" / "repetition"
    folder.mkdir(parents=True)
    path = folder / "sample.json"
    recipes = [dict(stream="sample", label="pilot", sha256="verified")]
    names = np.array(["a", "b"])
    rows, transfers = summarize(
        np.array([0, 100, 200]), names, np.array([0, 100]), np.array([0, 1]), np.array([0, 0])
    )
    item = dict(stream="sample", sha256="verified", width=64, groups=rows, pairs=transfers, eligible=72)
    path.write_text(json.dumps(item))
    counts, earlier = report.passages(recipes)
    assert len(counts) == 3
    assert len(earlier) == 1 and earlier[0]["n"] == 1
    with pytest.raises(ValueError, match="unverified"):
        report.passages([dict(recipes[0], sha256="different")])
    item["groups"]["all"]["earlier_doc"] = 0
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="count"):
        report.passages(recipes)
