import pytest

from climb import transfer, trajectory


def picks():
    return dict(
        base=trajectory.BASE,
        selection=dict(science="retained", top_science="peak", math="online"),
        rows=[
            dict(name=name, method=method, lineage=chain, eligible=True)
            for name, method, chain in [
                ("peak", "science", "peak"),
                ("retained", "science", "retained"),
                ("plain", "math", "plain"),
                ("dec", "math", "plain / dec"),
                ("online", "rloo", "plain / dec / online"),
            ]
        ],
    )


def test_transfer_uses_selected_science_and_all_math_ancestors():
    tasks = transfer.stages(picks(), trajectory.CHILDREN[1])
    assert [t["original"] for t in tasks] == ["retained", "plain", "dec", "online"]
    assert [t["parent"] for t in tasks] == [trajectory.CHILDREN[1]] * 2 + ["j-math-1", "j-math-2"]
    assert tasks[-1]["original_parent"] == "dec"
    assert tasks[-1]["name"] == "j-math-3"


def test_no_lineage_skip_or_implicit_substitution():
    data = picks()
    data["rows"][-2]["lineage"] = "dec"
    with pytest.raises(ValueError, match="broken chain"):
        transfer.stages(data, trajectory.CHILDREN[0])
    with pytest.raises(ValueError, match="pretraining family"):
        transfer.stages(picks(), "released")
    data = picks()
    data["rows"][-1]["eligible"] = False
    with pytest.raises(ValueError, match="unsupported specialist"):
        transfer.stages(data, trajectory.CHILDREN[0])


def test_supervision_and_policy_options_are_separate():
    _, math, _, policy = transfer.stages(picks(), trajectory.CHILDREN[0])
    sup = dict(
        method="math",
        initial=dict(source=trajectory.BASE, sha256="parent"),
        lr=0.0002,
        seed=1337,
        pools="equations*8,agreed*4",
        epochs=1,
        batch_tokens=12288,
        positive_weight=0.4,
        loss_kernel=True,
        flat_fit=True,
        route_kernel=True,
        replay_graph=True,
        retain_kl=0.5,
        reference="parent",
    )
    args = transfer.options(math, sup)
    assert args[:6] == ["-m", "climb.fit", "--name", "j-math-1", "--source", trajectory.CHILDREN[0]]
    assert args[args.index("--pools") + 1] == sup["pools"]
    assert args[args.index("--retain-kl") + 1] == "0.5"
    spaced = transfer.options(math, dict(sup, save_every=2000, order_sha256="digest"))
    assert "--record-order" in spaced and "--record-order" not in args
    assert spaced[spaced.index("--save-every") + 1] == "2000"
    assert set(["--route-kernel", "--loss-kernel", "--flat-fit", "--replay-graph"]) <= set(args)
    cfg = dict(
        method="rloo",
        initial=dict(source="dec"),
        lr=0.000005,
        seed=1337,
        pools="gsm,agreed,orca",
        count=16384,
        width=128,
        draws=4,
        limit=320,
        minimum=32,
        cache="bf16",
        batch_tokens=12288,
        loss_kernel=True,
        route_kernel=True,
    )
    args = transfer.options(policy, cfg)
    assert args[:6] == ["-m", "climb.policy", "--name", "j-math-3", "--source", "j-math-2"]
    assert "--minimum" in args and "--route-kernel" in args and "--loss-kernel" not in args
    assert args[args.index("--count") + 1] == "16384"
    repeated = transfer.options(policy, dict(cfg, epochs=4))
    assert repeated[repeated.index("--epochs") + 1] == "4"


def test_only_the_parent_can_change():
    first = dict(initial=dict(source="A", sha256="a"), retain_kl=0.5, reference="a", seed=7)
    second = dict(initial=dict(source="B", sha256="b"), retain_kl=0.5, reference="b", seed=7)
    assert transfer.signature(first, "A") == transfer.signature(second, "B")
    with pytest.raises(ValueError, match="retention anchor"):
        transfer.signature(dict(second, reference="a"), "B")
    assert transfer.signature(first, "A") != transfer.signature(dict(second, seed=8), "B")
