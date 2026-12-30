import pytest

from climb.near_math import Index
from climb.near_science import FIELDS, scan, split_prompt


@pytest.mark.parametrize(
    "text", ["a", "Question: apple", "Question:  \nAnswer:", "Question: a\nAnswer: fruit"]
)
def test_rejects_incomplete_context_and_answer_tokens(text):
    with pytest.raises(ValueError, match="structure"):
        split_prompt(text)


def test_never_match_empty_support_and_separate_fields():
    indexes = {key: Index() for key in FIELDS}
    indexes["question"].add(1, "How many of the 3 jars?")
    indexes["support"].add(2, "Some facts about jars.")
    fields = split_prompt("Question: How many of the 8 jars?\nAnswer:")
    assert list(scan(indexes, fields)) == [(1, "question", "template")]
    fields = split_prompt("Some facts about jars.\nQuestion: What can hold water?\nAnswer:")
    assert list(scan(indexes, fields)) == [(2, "support", "literal")]
    fields = split_prompt("How many of the 3 jars?\nQuestion: Some facts about jars.\nAnswer:")
    assert not list(scan(indexes, fields))


def test_mostly_shared_passage():
    indexes = {k: Index() for k in FIELDS}
    sentence = (
        "The force applied to a stationary object should be evaluated by examining each vector separately."
    )
    indexes["support"].add(79, sentence)
    fields = split_prompt("For instance, " + sentence + "\nQuestion: Which force?\nAnswer:")
    assert list(scan(indexes, fields)) == [(79, "support", "trigrams")]


def test_union_of_direct_and_similarity_hits(tmp_path, monkeypatch):
    from climb import paired
    from climb.runtime import write_json

    monkeypatch.setattr(paired, "run_dir", lambda n: tmp_path / n)
    monkeypatch.setattr(paired, "exclusions", lambda *args: {("sciq", "test"): {0, 1}})
    for name in ("a", "b"):
        folder = tmp_path / name
        folder.mkdir()
        write_json(folder / "complete.json", dict(suite="test", splits={"sciq": "test"}))
        write_json(
            folder / "sciq.json",
            [dict(id=i, gold=0, acc=int(i < 3 and name == "a"), acc_norm=1) for i in range(8)],
        )
    result = paired.compare_items("a", "b", ["sciq"], 417, 500, clean=True, omit={("sciq", "test"): {1, 2}})
    assert result["sciq/acc"]["n"] == 5 and result["sciq/acc"]["delta"] == 0
    with pytest.raises(ValueError, match="invalid excluded"):
        paired.compare_items("a", "b", ["sciq"], 417, 100, omit={("sciq", "test"): {8}})


def test_adjusted_sensitivity_keeps_primary_results(monkeypatch):
    from climb import scoreboard as s

    def dummy(a, b, items, seed, reps, omit):
        values = {}
        for t in items:
            n = 10 - int(t in ("sciq", "gsm8k"))
            values[t + "/" + s.METRICS[t]] = dict(
                n=n, wins=1, losses=1, reference=0.4, candidate=0.4, delta=0.0
            )
        if "sciq" in items:
            values["science"] = dict(reference=0.4, candidate=0.4, delta=0.0)
        return values

    monkeypatch.setattr(s, "compare_items", dummy)
    tests = [
        dict(name=f, role=f, n=10, task=t, delta=0.1)
        for f in s.PRIMARY
        for t in s.METRICS.keys() | {"science"}
    ]
    s.attach_sensitivity(tests, {("sciq", "test"): {1}, ("gsm8k", "test"): {3}})
    assert all(r["delta"] == 0.1 and r["filtered_delta"] == 0 for r in tests)
    assert [r["filtered_n"] for r in tests if r["task"] == "science"] == [29, 29]
    assert [r["filtered_n"] for r in tests if r["task"] == "gsm8k"] == [9, 9]
    assert sum("filtered_wide_low" in r for r in tests) == 4
