from climb.math_proxy import shape, suitable


def test_numbered_variants_excluded():
    assert shape("A cyclist rides 38.1 km.") == shape(" A CYCLIST rides 3,210 km ")
    assert shape("There are 7 cartons.") != shape("There are 7 cups.")


def test_proxy_numeric_answer_constraints():
    item = dict(
        problem_source="augmented_gsm8k",
        problem="Jo has two gardens. In the first she counts four red flowers and in the second six more. How many flowers are in the gardens?",
        expected_answer="10",
        generated_solution=r"The number of flowers in the two gardens combined is four plus six, so we obtain \boxed{10}.",
    )
    assert suitable(item) == (item["problem"], "10")
    assert suitable(dict(item, problem_source="gsm8k")) is None
    assert suitable(dict(item, problem=item["problem"] + " <|end|>")) is None
    assert suitable(dict(item, expected_answer="11")) is None
