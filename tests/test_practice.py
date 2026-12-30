import pytest

from climb import practice


def test_pick_keeps_one_question_per_template_and_matches_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(practice, "DATA", tmp_path)
    sources = []
    for i in (0, 1):
        path = tmp_path / f"s{i}.parquet"
        path.write_bytes(bytes([i]))
        sources.append(path)
        table = path.with_suffix(".tsv")
        table.write_text(f"0\t1\tcommon\n1\t2\t{10+i}\n2\t{3+i}\t{20+i}\n")
        practice.write_json(
            path.with_suffix(".json"),
            dict(
                sha256=practice.digest(table),
                source=practice.digest(path),
                eligible={"1": 1, "2": 1, str(3 + i): 1},
            ),
        )
    picked = practice.pick(sources, {1: 1, 2: 2, 3: 2})
    assert len(picked) == 5
    assert picked[0, 0] == 1 and (1, 0) not in picked
    assert picked[0, 2] == 3 and picked[1, 2] == 4
    with pytest.raises(ValueError, match="insufficient"):
        practice.pick(sources, {1: 2, 2: 1, 3: 1})
    table.write_text("0\t1\tcommon\n")
    with pytest.raises(ValueError, match="source or scan"):
        practice.pick(sources)


def test_examples_are_streamed_from_two_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"question": ["q"], "code": ["a"], "other": ["unused"]}), path)
    assert list(practice.examples(path)) == [{"question": "q", "code": "a"}]
