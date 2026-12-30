from types import SimpleNamespace

import numpy as np
import pytest

from climb.instruction import encode_chat
from climb.rewrite_traces import checked_trace, shorter


def test_source_constraints():
    row = dict(question="Two piles of 18 and 9 pebbles.", answer="<<18+9=27>>27\n#### 27")
    target = "\\boxed{27}"
    assert checked_trace(row, "Add 9 to 18", target) == "18+9 = 27"
    assert checked_trace(row, "Add 9 to 17", target) is None
    assert checked_trace(row, "Add 9 to 18", "\\boxed{28}") is None
    bad = dict(row, answer="<<18-9=27>>27\n#### 27")
    assert checked_trace(bad, "Add 9 to 18", target) is None


class Characters:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)))


def test_rewriting_cannot_change_effort_or_prompt():
    tok = Characters()
    example = ("What is 5 plus 9?", "some reasoning " * 32, "\\boxed{14}")
    ids, start = encode_chat(tok, *example)
    result = shorter(tok, np.array(ids), start, example, "5+9 = 14")
    assert len(result) < len(ids) and ids[:start] == result[:start]
    assert shorter(tok, ids, start, example, "x" * 1000) == ids
    ids[0] = -1
    with pytest.raises(ValueError, match="effort"):
        shorter(tok, ids, start, example, "5+9 = 14")
