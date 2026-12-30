import random

import pytest

from climb.near_math import Index, summary, triples, user_text, words


def test_exact_numbers_symbols_and_repeated_words():
    idx = Index()
    idx.add(("a", 0), "Can you add 1,000.50 and 8?")
    idx.add(("b", 7), "can you add 2 and 9!")
    assert idx.match("CAN YOU ADD 1,000.50 AND 8?") == {("a", 0): "literal", ("b", 7): "template"}
    assert not idx.match("can you multiply 2 and 9!")
    assert len(triples(words("yes " * 20))) == 1
    assert words("###") == ()
    assert idx.match("!!!") == {}
    with pytest.raises(ValueError, match="repeated item"):
        idx.add(("a", 0), "Different text")


def test_jaccard_at_half_below_half_and_minimum_size():
    idx = Index()
    idx.add(("a", 0), "a b c d e f g h i j k l m n")
    idx.add(("a", 1), "a b c d e f g h i j k")
    assert idx.match("a b c d e f g h i j r s t u") == {("a", 0): "trigrams"}
    assert idx.match("a b c d e f g h i x r s t u") == {}
    assert idx.match("a b c d e f g h i j") == {}
    assert idx.match("a b c d e f g h i j k") == {("a", 1): "literal"}
    counts = summary(idx, ["a b c d e f g h i j r s t u"] * 2)
    assert counts["matched"] == 2 and counts["hits"]["trigrams"]["a"] == [0]


def test_index_matches_set_intersection():
    idx = Index()
    rng = random.Random(7331)
    questions = [rng.choices("abcdefg", k=rng.randint(8, 32)) for _ in range(40)]
    for i, q in enumerate(questions):
        idx.add(i, " ".join(q))
    for question in questions:
        sample = question[:-2] + ["x", "z"]
        a = triples(sample)
        found = set(idx.match(" ".join(sample)))
        expected = set()
        for i, q in enumerate(questions):
            b = triples(q)
            if min(len(a), len(b)) >= 10 and len(a & b) / len(a | b) >= 0.5:
                expected.add(i)
        assert found == expected


def test_extract_only_user():
    class Dummy:
        def decode(self, ids, skip_special_tokens):
            return ids

    with pytest.raises(ValueError, match="chat wrapper"):
        user_text(Dummy(), "empty")
    assert (
        user_text(
            Dummy(),
            "<|system|> sys<|end|><|user|> Can I?\n\nPut your final answer inside \\boxed{}.<|end|><|assistant|>",
        )
        == "can i?"
    )


def test_filtered_score_reads_original_ids_and_same_decoder(tmp_path, monkeypatch):
    import json
    from climb import near_math as nm, report
    from climb.fetch import digest

    for module in (nm, report):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(nm, "run_dir", lambda name: tmp_path / name)
    dest = tmp_path / "audit" / "evaluations"
    dest.mkdir(parents=True)
    monkeypatch.setattr(nm, "RECEIPT", dest.parent / "near-math.json")

    def save(f, **kwargs):
        f.write_text(json.dumps(kwargs))

    save(
        nm.RECEIPT,
        totals={"gsm8k-dev": 3},
        excluded={"gsm8k-dev": [1]},
        pools={"a": {"records": 1, "hits": {"trigrams": {"gsm8k-dev": [1]}}}},
    )
    assert report.near_questions()[-1]["kept"] == 2
    for name, values in (("left", [0, 1, 0]), ("right", [1, 0, 0])):
        key = name + "-math-dev"
        folder = tmp_path / key
        folder.mkdir()
        run = dict(suite="dev", model={"sha256": name}, evaluator="v1", budget=512)
        if name == "right":
            run["proxy"] = None
        save(folder / "run.json", config=run)
        path = folder / "gsm8k-dev.json"
        path.write_text(json.dumps([dict(id=i, correct=v) for i, v in enumerate(values)]))
        journal = folder / "metrics.jsonl"
        journal.write_text("test\n")
        save(
            dest / (key + "-online.json"),
            suite="dev",
            sha256=name,
            evaluator="v1",
            metrics=digest(journal),
            predictions={"gsm8k-dev": digest(path)},
        )
    nm.compare("left", "right", "dev")
    row = report.pair_records()[0]
    assert row["questions"] == 2 and row["delta"] == 0.5 and row["filter"] == "exclude similar math prompts"
    save(folder / "run.json", config=dict(run, budget=1024))
    with pytest.raises(ValueError, match="settings"):
        nm.compare("left", "right", "dev")
    path.write_text("[]")
    with pytest.raises(ValueError, match="predictions"):
        nm.compare("left", "right", "dev")
