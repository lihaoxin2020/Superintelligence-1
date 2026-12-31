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


def test_arithmetic_checks_cover_the_sets_in_the_selected_training_history(tmp_path, monkeypatch):
    from climb import report
    from climb.near_math import check_training_sets
    from climb.runtime import write_json

    monkeypatch.setattr(report, "ROOT", tmp_path)
    audit = tmp_path / "audit"
    audit.mkdir()
    tiny = {}
    for style in ("plain", "named"):
        key = "tiny_" + style
        item = dict(name=key, records=2, digests={"tokens.u16": "test-" + style})
        tiny[key] = item
        folder = tmp_path / "practice" / key
        folder.mkdir(parents=True)
        write_json(folder / "manifest.json", item)
    practice = dict(datasets=tiny, exact_matches=0, near_matches=0)
    write_json(audit / "practice.json", practice)
    common = dict(records=3, sha256="base")
    write_json(audit / "math-supervision.json", dict(pools={"first": dict(common, hits=[])}))
    near = dict(
        pools={"first": dict(common, hits=dict(literal={}, template={}, trigrams={"m": [2]}))},
        totals={"m": 10},
        excluded={"m": [2]},
    )
    write_json(audit / "near-math.json", near)
    folder = tmp_path / "runs" / "fit"
    folder.mkdir(parents=True)
    sources = dict(tiny_plain=tiny["tiny_plain"], first=dict(records=3, digests={"tokens.u16": "base"}))

    def check():
        write_json(folder / "run.json", dict(config=dict(datasets=sources)))
        return check_training_sets(tmp_path, {"fit": {"kind": "math"}, "base": {"kind": "pretrain"}})

    assert set(check()) == {"practice", "supervision"}
    hashes = {"first": "base"}
    rollouts = dict(corpora={"first": {"tokens.u16": "base"}}, pools="first")
    pairs = dict(datasets={"p": dict(settings={"pools": "first"}, source_hashes=hashes)})
    for kind, cfg in [("rloo", rollouts), ("preference", pairs), ("rejection", pairs)]:
        write_json(folder / "run.json", dict(config=cfg))
        assert check_training_sets(tmp_path, {"fit": {"kind": kind}}) == check()
    for key in (hashes, rollouts["corpora"]["first"]):
        field = next(iter(key))
        key[field] = "mismatch"
        write_json(folder / "run.json", dict(config=pairs if key is hashes else rollouts))
        kind = "rejection" if key is hashes else "rloo"
        with pytest.raises(ValueError, match="math supervision"):
            check_training_sets(tmp_path, {"fit": {"kind": kind}})
        key[field] = "base"
    rows = report.near_questions()
    assert len(rows) == 4 and rows[-1]["kept"] == 9
    assert all(r["matched"] == 0 for r in rows if r["source"].startswith("tiny_"))
    sources["first"]["records"] = 2
    with pytest.raises(ValueError, match="math supervision"):
        check()
    sources["first"]["records"] = 3
    sources["tiny_plain"] = tiny["tiny_named"]
    with pytest.raises(ValueError, match="arithmetic training"):
        check()
    write_json(audit / "practice.json", dict(practice, near_matches=1))
    with pytest.raises(ValueError, match="overlaps"):
        report.near_questions()
    write_json(audit / "practice.json", practice)
    write_json(tmp_path / "practice" / "tiny_plain" / "manifest.json", {})
    with pytest.raises(ValueError, match="screened data"):
        report.near_questions()
