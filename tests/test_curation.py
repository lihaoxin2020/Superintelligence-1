import itertools
import random

import numpy as np
import pytest

from climb.exercises import KINDS, exercises, generate
from climb.mix import Pool
from climb.prepare import curated_reject


def test_worked_exercises():
    rng = random.Random(9187)
    for name in KINDS:
        for _ in range(100):
            ex = generate(name, rng)  # construction also checks the answer
            assert isinstance(ex.answer, int)
            assert ex.question and ex.reasoning and ex.kind == name
            assert f"\\boxed{{{ex.answer}}}" in ex.format(1)
    rows = [x["text"] for x in itertools.islice(exercises(), 1000)]
    assert len(set(rows)) == 1000
    assert rows == [x["text"] for x in itertools.islice(exercises(), 1000)]
    assert next(exercises(721))["text"] != rows[0]
    with pytest.raises(ValueError):
        generate("invalid", rng)


def test_answer_filter():
    item = dict(
        problem_source="augmented_math",
        problem="A simple problem",
        expected_answer=r"\frac{1}{2}",
        generated_solution=r"Result: \boxed{\frac{1}{2}}",
    )
    seen = set()
    assert curated_reject("openmath2", item, seen) is None
    assert (
        curated_reject("openmath2", {**item, "problem": " a SIMPLE   problem  "}, seen)
        == "repeated_question"
    )
    for sol in (item["generated_solution"] + r" but \boxed{2}", "missing", r"\boxed{\frac{1}{2}0}"):
        assert curated_reject("openmath2", {**item, "generated_solution": sol}, set()) == "unmatched_answer"
    assert curated_reject("openmath2", {**item, "problem_source": "gsm8k"}, set()) == "not_augmented"
    assert curated_reject("cosmo2", dict(format="story"), set()) == "not_textbook"
    assert curated_reject("cosmo2", dict(format="textbook_academic"), set()) is None
    assert curated_reject("finemath", {}, set()) is None


def test_extension_preserves_primary_and_skips_duplicate(tmp_path):
    import json

    from climb.fetch import digest

    for name, keys in (("a", [1, 2]), ("b", [1, 3])):
        dest = tmp_path / "pools" / name
        dest.mkdir(parents=True)
        np.array([keys[0], 32000, keys[1], 32000], dtype="<u2").tofile(dest / "ids.u16")
        np.array([0, 2, 4], dtype="<u8").tofile(dest / "offsets.u64")
        np.array(keys, dtype="<u8").tofile(dest / "hash.u64")
        (dest / "manifest.json").write_text(
            json.dumps(dict(documents=2, tokens=4, sha256=digest(dest / "ids.u16")))
        )
    a = Pool("a", tmp_path, 42)
    old = Pool("a", tmp_path, 42)
    a.extend(Pool("b", tmp_path, 42))
    seen, baseline = set(), set()
    for _ in range(2):
        np.testing.assert_array_equal(a.next(seen), old.next(baseline))
    assert a.next(seen)[0] == 3
    with pytest.raises(ValueError, match="exhausted"):
        a.next(seen)
    assert seen == {1, 2, 3}
    assert a.extra.collisions == 1
