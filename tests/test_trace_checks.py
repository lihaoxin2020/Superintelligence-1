import pytest

from climb.trace_checks import classify, contrast, tally


def answer(lines, result="8"):
    return "<think>\n" + lines + "\n</think>\n\n\\boxed{" + result + "}"


def test_check_is_exact_for_every_line_and_the_box():
    assert classify(answer("(4*2+1) / 2 = 4.5\n4.5+3.50=8.00")) == "balanced"
    assert classify(answer("1-2=-1\n-1 + 9=8", "8.0")) == "balanced"
    assert classify(answer("1/3=0.333\n4+4=8")) == "unequal"
    assert classify(answer("4/0=8")) == "unequal"
    assert classify(answer("4+4=8", "9")) == "different"
    assert classify(answer("4+4=8\n4*4=15", "14")) == "unequal"
    # Agreement between neighboring equations or relevance to the prompt is not required.
    assert classify(answer("2*3=6\n4*2=8")) == "balanced"


@pytest.mark.parametrize(
    "body",
    [
        "3**2=9",
        "4+4=8.\n3=3",
        "8=8",
        "4+4=8 dollars",
        "4+4=8\nthen stop",
        "",
        "1 1+2=13",
        "4+4=8=8",
        "3//2=1",
        "1000000000 " * 25 + "+1=8",
        "2e4+2=20002",
    ],
)
def test_unrecognized_syntax_never_gets_a_math_verdict(body):
    assert classify(answer(body)) == "other"
    assert classify(answer("4+4=8") + " extra") == "other"
    assert classify(answer("4/0=0\nfour=5")) == "other"


def test_tallies_and_paired_changes_account_for_regressions_too():
    x = [("balanced", 0), ("balanced", 1), ("unequal", 0), ("other", 0), ("balanced", 1)]
    y = [("balanced", 1), ("balanced", 1), ("balanced", 1), ("other", 0), ("different", 0)]
    row = tally(y)
    assert row["balanced_right"] == 3 and row["other_wrong"] == row["different_wrong"] == 1
    assert row["correct"] == 3 and row["n"] == 5
    v = contrast(x, y)
    assert v["both_gains"] == 1 and v["both_losses"] == 0 and v["both_n"] == 2
    assert v["new_gains"] == v["lost_losses"] == v["neither_n"] == 1
    assert v["delta"] == 1
    with pytest.raises(ValueError):
        contrast(x, y[1:])
    with pytest.raises(ValueError):
        tally([("other", 2)])
    with pytest.raises(ValueError):
        tally([("ok", 1)])


def test_report_rechecks_margins_and_both_development_splits(tmp_path, monkeypatch):
    import json
    from climb import report

    monkeypatch.setattr(report, "ROOT", tmp_path)
    assert report.trace_records() == ([], [])
    a = [("balanced", 1), ("unequal", 0), ("other", 0), ("balanced", 0)]
    b = [("balanced", 1), ("balanced", 1), ("different", 0), ("unequal", 0)]
    names = [f"fit-{i}" for i in range(10)]
    rows, changes = [], []
    for i, name in enumerate(names):
        folder = tmp_path / "runs" / name
        folder.mkdir(parents=True)
        (folder / "complete.json").write_text(json.dumps({"checkpoint_sha256": name}))
        for task, k in [("gsm8k-dev", 128), ("openmath-proxy", 256)]:
            rows.append(dict(name=name, sha256=name, task=task, **tally((a if not i else b) * k)))
            if 1 <= i <= 6:
                changes.append(
                    dict(task=task, reference=names[0], candidate=name, **contrast(a * k, b * k))
                )
    path = tmp_path / "audit" / "trace_checks.json"
    path.parent.mkdir()
    path.write_text(json.dumps(dict(counts=rows, changes=changes)))
    assert report.trace_records() == (rows, changes)
    for k, v, message in [
        ("both_losses", 1, "incorrect trace changes"),
        ("both_n", 1, "incorrect trace changes"),
        ("new_gains", 512, "impossible trace transitions"),
    ]:
        path.write_text(json.dumps(dict(counts=rows, changes=[dict(changes[0], **{k: v})] + changes[1:])))
        with pytest.raises(ValueError, match=message):
            report.trace_records()
    for k, v, message in [
        ("sha256", "wrong", "different trace weights"),
        ("balanced_wrong", 1, "incorrect trace counts"),
    ]:
        path.write_text(json.dumps(dict(counts=[dict(rows[0], **{k: v})] + rows[1:], changes=changes)))
        with pytest.raises(ValueError, match=message):
            report.trace_records()
    path.write_text(json.dumps(dict(counts=rows, changes=changes[1:])))
    with pytest.raises(ValueError, match="incomplete development"):
        report.trace_records()
