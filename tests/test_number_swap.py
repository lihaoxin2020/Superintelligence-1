"""Only digit sequences may change between the two matched practice plans."""

import pytest

from climb.arithmetic_data import Reject, program
from climb.number_swap import candidates, guarded_numbers, digit_aligned


QUESTION = "A concert hall has 95 tickets and sells 24 on Friday and 18 on Saturday. How many remain?"
CODE = '''def simple_math_problem():
    """A concert hall has 95 tickets and sells 24 on Friday and 18 on Saturday. How many remain?"""
    tickets = 95
    first = 24
    second = 18
    sold = first + second
    return tickets - sold
'''


def test_recompute_in_place_with_different_answers():
    before, _ = program(CODE, QUESTION)
    variants = list(candidates(QUESTION, CODE, before, 739))
    assert len(variants) == 3
    assert len({v.steps[-1].result for v in variants} | {before[-1].result}) == 4
    assert variants == list(candidates(QUESTION, CODE, before, 739))
    for v in variants:
        assert v.question == QUESTION.replace(str(v.old), str(v.new))
        assert len(v.question) == len(QUESTION)
        after, _ = program(CODE, QUESTION, replace_literal=(v.old, v.new))
        assert v.steps == after
        a, b, c = [v.new if i == v.old else i for i in (95, 24, 18)]
        assert 0 < c < b < a
        assert after[0].result == b + c
        assert after[1].result == a - b - c
        assert all(x.label == y.label for x, y in zip(before, after, strict=True))


@pytest.mark.parametrize(
    "q",
    [
        "There are 15 years and 21 days.",
        "I paid $12.35 to buy 15.",
        "How many are 1,200 fewer than 10,000?",
        "A 12% discount on 15.",
        "The size is 15cm by 2.",
        "He was in 16th place at the start.",
        "In 2020, he bought 45.",
        "What is 15/31 of 30?",
        "A 12:35 train with 15 passengers.",
    ],
)
def test_number_exclusions(q):
    assert not guarded_numbers(q)


def test_reject_ambiguous_constants_and_width_changes():
    assert guarded_numbers(
        "At lunch, 20 seats are filled. Another 20 fill up. There are 32 still empty."
    ) == [32]
    assert guarded_numbers("A chef cooks seven hot meals and 7 salads, then prepares 15 bags.") == [15]
    with pytest.raises(Reject, match="substitution"):
        program(CODE, QUESTION, replace_literal=(18, 1.5))
    with pytest.raises(Reject, match="substitution"):
        program(CODE, QUESTION, decimals=True, replace_literal=(18, 19))
    assert digit_aligned([9, 1, 0], [9, 2, 0], {1, 2, 3})
    assert not digit_aligned([9, 1, 0], [8, 2, 0], {1, 2, 3})
    assert not digit_aligned([9, 1, 0], [9, 0, 0], {1, 2, 3})
    assert not digit_aligned([9, 1, 0], [9, 1, 2, 0], {1, 2, 3})


def test_constants_are_replaced_by_source_occurrence_not_intermediate_value():
    q = "A teacher buys 14 pens and 10 rulers, and sells them for 24 dollars each. What does she earn?"
    code = f'''def simple_math_problem():
    """{q}"""
    num_items = 14 + 10
    return num_items * 24'''
    seq, _ = program(code, q, replace_literal=(24, 25))
    assert seq[-1].expression == "24*25" and seq[-1].result == 600
    assert seq[0].expression == "14+10"


def test_generated_pairs_keep_chat_prompts_and_non_digits():
    from climb.number_build import replacements
    from climb.practice_build import versions

    class DigitTokenizer:
        # A single-character tokenizer exercises the encoding and response boundary.
        def encode(self, s, *, add_special_tokens=False):
            from types import SimpleNamespace

            return SimpleNamespace(ids=list(s.encode("ascii")))

    class Clean:
        def iter(self, text):
            return iter(())

    tok = DigitTokenizer()
    before, _ = program(CODE, QUESTION)
    base = versions(tok, QUESTION, before)
    r = dict(question=QUESTION, code=CODE)
    digits = set(range(48, 58))
    changed = list(replacements(r, QUESTION, before, tok, Clean(), base, digits))
    assert len(changed) == 3
    assert list(replacements(r, QUESTION, before, tok, Clean(), base, set())) == []
    for v, examples in changed:
        assert len(examples) == 2
        for (a, na), (b, nb) in zip(base, examples, strict=True):
            assert na == nb and a[:na] != b[:nb] and a[na:] != b[nb:]
            assert digit_aligned(a, b, digits)


def test_distinct_ranked_pairs():
    from climb.number_pairs import items, take

    def entry(tag, n, r):
        return dict(steps=n, rank=r, key=tag, original=tag, variant=tag + "b", answer=2, new_answer=3)

    data = [entry("x", 1, 15), entry("y", 1, 9), entry("z", 6, 7), entry("t", 3, 20)]
    actual = take(data, {1: 1, 3: 1})
    assert [r["key"] for r in actual] == ["z", "y"]
    assert items(actual) == [("z", "2"), ("zb", "3"), ("y", "2"), ("yb", "3")]
    with pytest.raises(ValueError, match="enough unused"):
        take(data, {1: 3})
    with pytest.raises(ValueError, match="duplicate"):
        take(data + [entry("z", 2, 17)], {2: 1, 3: 1})


def test_exact_batched_sequence_and_template_alignment():
    import numpy as np
    from climb.number_match import fingerprint, specs

    class Tiny:
        def __init__(self):
            self.lengths = np.array([10, 15, 14, 11, 23], dtype=np.uint64)
            self.prompts = np.array([3, 7, 9, 5, 19], dtype=np.uint16)

        def __len__(self):
            return len(self.lengths)

    assert specs("plain")[1].endswith("tiny_plain,tiny_number1_plain,tiny_number2_plain,tiny_number3_plain")
    control = {"shared": Tiny(), "tiny_named": Tiny()}
    trial = {**control, **{f"tiny_number{i}_named": Tiny() for i in (1, 2, 3)}}
    reps = dict.fromkeys(trial, 1)
    baseline = fingerprint(control, {"shared": 1, "tiny_named": 4}, 40, 1337)
    assert fingerprint(trial, reps, 40, 1337) == baseline
    assert fingerprint(trial, reps, 40, 7331) != baseline
    trial["tiny_number1_named"].prompts[:2] = [4, 6]
    new = fingerprint(trial, reps, 40, 1337)
    assert new["positions"] == baseline["positions"] and new["labels"] == baseline["labels"]
    assert new["batches"] != baseline["batches"]


def test_pair_metrics_do_not_count_equal_parse_failures():
    from climb.number_eval import flags, metrics, paired

    def rows(values):
        return [
            dict(id=i, prediction=v, valid=int(v is not None), correct=int(v == str(i % 2 + 1)))
            for i, v in enumerate(values)
        ]

    a = rows(["1", "2", "1", "1", None, None, "1", None])
    m = metrics(a)
    assert m["pairs/n"] == 4 and m["pairs/original"] == 0.75 and m["pairs/variant"] == 0.25
    assert m["pairs/both"] == 0.25 and m["pairs/same"] == 0.5
    assert m["pairs/parseable_n"] == 2 and m["pairs/same_n"] == 1
    rnd = flags(rows(["1", "2", "1", "1", None, None, "1", None] * 32))
    perfect = flags(rows(["1", "2"] * 128))
    assert all(v["delta"] == v["low"] == v["high"] == 0 for v in paired(rnd, rnd, reps=200).values())
    effect = paired(rnd, perfect, reps=1000)
    assert effect["same"]["delta"] == -0.5 and effect["both"]["delta"] == 0.75
    assert 0 < effect["both"]["low"] < 0.75 < effect["both"]["high"] < 1
    with pytest.raises(ValueError, match="paired"):
        flags(a[:-1])
    with pytest.raises(ValueError, match="order"):
        flags(list(reversed(a)))
    with pytest.raises(ValueError, match="valid"):
        metrics(rows([None, None]))


def test_blind_question_review_hides_the_original_position(monkeypatch):
    import numpy as np
    from climb import number_review as review

    assert review.join("30 bags of 5", "31 bags of 5") == "[30 | 31] bags of 5"
    with pytest.raises(ValueError, match="one number"):
        review.join("35 bags", "37 boxes")
    monkeypatch.setattr(review, "SIZE", 4)
    original = [(np.array([1, 2, 3]), 2) for _ in range(12)]
    modified = [(np.array([4, 2, 8]), 2) for _ in range(5)] + original[:7]
    sample = review.select([original, modified, modified])
    assert sample == review.select([original, modified, modified])
    assert len({i for _, i, _ in sample}) == 4
    assert all(i < 5 and flip in (0, 1) for _, i, flip in sample)
    with pytest.raises(ValueError, match="distinct"):
        review.select([original, original])
