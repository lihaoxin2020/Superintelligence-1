import hashlib
import json

import pytest

from climb.adapt_data import Question
from climb.cache_science import Cached


def test_frozen_question_digest_and_batch_dimensions():
    src = Question([([4, 5, 6, 7], 1), ([4, 5, 6, 9, 10], 2)], 1, [4, 8])
    record = [src.pairs, src.label, src.chars]
    serialized = json.loads(json.dumps([record]))
    meta = dict(records=1, sha256=hashlib.sha256(repr(src).encode()).hexdigest())
    data = Cached(meta, serialized)
    assert data[0] == src and len(data) == 1
    assert data.lengths == [4] and data.widths == [2]
    serialized[0][0][0][0][1] = 10
    with pytest.raises(ValueError, match="invalid science"):
        Cached(meta, serialized)
