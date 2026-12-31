import pytest

from climb.lessons import match, FIELDS


def test_treatments_may_change_initial_weights_only():
    a = dict(initial={"source": "H"}, steps=2, pools="sums", order_sha256="abc", lr=0.0002)
    b = dict(a, initial={"source": "lesson"})
    history = [{k: i for k in FIELDS} for i in (1, 2)]
    match(a, b, history, history)
    for k, value in (("pools", "texts"), ("lr", 0.01), ("order_sha256", "cba")):
        with pytest.raises(ValueError, match="different lesson settings"):
            match(a, {**b, k: value}, history, history)
    with pytest.raises(ValueError, match="unmatched steps"):
        match(a, b, history, history[:1])
    for field in FIELDS:
        changed = [history[0], {**history[1], field: 0}]
        with pytest.raises(ValueError, match="different lesson schedule"):
            match(a, b, history, changed)
