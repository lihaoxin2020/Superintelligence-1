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
    blocked = practice.pick(sources, {1: 1, 2: 1, 3: 1}, blocked=["10", "21"])
    assert (0, 1) not in blocked and (1, 2) not in blocked
    assert (1, 1) in blocked and (0, 2) in blocked
    with pytest.raises(ValueError, match="insufficient"):
        practice.pick(sources, {1: 1, 2: 2, 3: 2}, blocked=["common"])
    table.write_text("0\t1\tcommon\n")
    with pytest.raises(ValueError, match="source or scan"):
        practice.pick(sources)


def test_examples_are_streamed_from_two_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"question": ["q"], "code": ["a"], "other": ["unused"]}), path)
    assert list(practice.examples(path)) == [{"question": "q", "code": "a"}]


def test_prompt_match_and_verified_replay(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from climb import adapt_data
    from climb.arithmetic_data import Trace
    from climb.instruction import Writer
    from climb.near_math import Index
    from climb.practice_build import NAMES, check_pair, versions

    class Char:
        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=[ord(c) for c in text])

        def decode(self, ids, skip_special_tokens):
            return "".join(chr(int(i)) for i in ids)

    tok = Char()
    q = "If there are 4 cats, how many paws are there?"
    steps = [Trace("4*4", 16, "paws")]
    data = versions(tok, q, steps)
    assert len(data[0][0]) + len("paws = ") == len(data[1][0])
    monkeypatch.setattr(adapt_data, "ROOT", tmp_path)
    for name, (seq, start) in zip(NAMES, data, strict=True):
        w = Writer(name, directory=tmp_path / "practice")
        w.add(seq, start)
        w.finish({"tiny": "test"})
    sources, reps = adapt_data.get_sources("math", ",".join(NAMES))
    assert reps == {k: 1 for k in NAMES}
    seen = set()
    protected = Index()
    check_pair(tok, sources, 0, data, protected, seen)
    with pytest.raises(ValueError, match="duplicate"):
        check_pair(tok, sources, 0, data, protected, seen)
    protected.add(1, q.replace("4", "8"))
    with pytest.raises(ValueError, match="protected"):
        check_pair(tok, sources, 0, data, protected, set())
    data[1][0][-3] = 10
    with pytest.raises(ValueError, match="replay"):
        check_pair(tok, sources, 0, data, protected, set())


def test_cohorts_share_no_input_files_and_have_identical_difficulty_weights():
    from climb.practice_build import template

    assert not set(practice.SPEC["files"]).intersection(practice.ADDITIONAL["files"])
    assert not set(practice.SPEC["hashes"]).intersection(practice.ADDITIONAL["hashes"])
    assert sum(practice.MORE.values()) + sum(practice.LIMITS.values()) == 2**20
    assert all(practice.MORE[k] == 3 * v for k, v in practice.LIMITS.items())
    assert template("They bought 32,000 apples at $8.") == template("THEY bought 800 apples at $7!")
    assert template("They bought 32 apples.") != template("They sold 32 apples.")
