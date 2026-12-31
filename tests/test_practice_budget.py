from climb.practice_budget import COMMON, closest, pools, totals


def test_total_inputs_exclude_one_token_per_example():
    d = dict(
        equations=dict(records=6961, tokens=1037733, labels=419336),
        agreed=dict(records=8078, tokens=2093711, labels=1368068),
        rephrased_equations=dict(records=23245, tokens=3381668, labels=1452426),
    )
    assert totals(d, COMMON) == dict(inputs=7505600, labels=3659166, examples=45245)
    plan = closest(d, dict(inputs=37700067, labels=15758074))
    assert pools(plan) == "equations*11,agreed,rephrased_equations*7"
    assert totals(d, plan) == dict(inputs=36933086, labels=16147746, examples=247364)


def test_closest_uses_source_order_breaks_tie_and_keeps_required_copies():
    d = {k: dict(records=1, tokens=3, labels=1) for k in COMMON}
    assert closest(d, dict(inputs=10, labels=5)) == dict(COMMON, rephrased_equations=2)
    assert closest(d, dict(inputs=1, labels=1)) == COMMON
    assert set(closest(d, dict(inputs=120, labels=65)).values()) == {12}
