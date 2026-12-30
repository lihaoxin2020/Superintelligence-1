from climb import teacher as t


def record():
    return dict(
        program="a*b x+c",
        question=(
            "A shop sells {a} bags of grapes, each holding {b} grapes, "
            "plus {c} loose grapes. How many individual grapes were sold?"
        ),
        steps=["Grapes in bags", "All grapes sold"],
    )


def test_template_validation_and_arithmetic():
    assert len(t.PROGRAMS) == len(t.PLANS) == 32
    for p in t.PROGRAMS:
        for seed in range(100):
            v = t.values(p, seed)
            assert len(set(v[k] for k in t.inputs(p))) == len(t.inputs(p))
            for i, (a, op, b) in enumerate(p.split()):
                z = v["xyzw"[i]]
                assert 2 <= z <= 4000
                if op == "/":
                    assert z * v[b] == v[a]
                if op == "-":
                    assert z + v[b] == v[a]
                if op == "*":
                    assert z // v[b] == v[a] and z % v[b] == 0
                if op == "+":
                    assert z - v[b] == v[a]
    r = record()
    assert t.valid_structure(r)
    for extra in (" plus {a}", " {evil}", " 3 more", "<|endoftext|>"):
        assert not t.valid_structure({**r, "question": r["question"][:-1] + extra + "?"})
    text, worked, answer = t.render(r, seed=101)
    assert "{" not in text and worked.endswith(f"= {answer}.")


def test_acceptance_requires_two_distinct_blind_solutions_and_audit(monkeypatch):
    r = record()
    q0, _, a0 = t.render(r, 400000)
    q1, _, a1 = t.render(r, 400001)
    assert q0 != q1
    responses = [r, dict(valid=True, answer=a0), dict(valid=True, answer=a1), dict(valid=True)]
    for fail_at in (1, 2, 3, 4):
        prompts = []

        def request(prompt, *args):
            i = len(prompts)
            prompts.append(prompt)
            return (responses[i] if i != fail_at else {"valid": False}), "fake", 100

        monkeypatch.setattr(t, "request", request)
        result = t.sample(0)
        assert result["status"] == ("solver_1", "solver_2", "audit", "accepted")[fail_at - 1]
        assert prompts[1].endswith(q0)
        if fail_at > 1:
            assert prompts[2].endswith(q1)
        for prompt in prompts[1:3]:
            assert r["program"] not in prompt and r["steps"][0] not in prompt
