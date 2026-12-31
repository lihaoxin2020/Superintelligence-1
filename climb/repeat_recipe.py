"""Rebuild the single selected scratch model with an independent pretraining initialization."""
import argparse
import shlex
import subprocess
import sys

from climb import finalists, joint, ledger, selection, trajectory, transfer
from climb.checkpoint import run_dir
from climb.fetch import ROOT, digest
from climb.runtime import write_json
from climb.verify import ensure, read


PARENTS = {
    trajectory.BASE: "h02-mix-73m-2500m",
    trajectory.CHILDREN[0]: "j03-repeat-73m-500m",
    trajectory.CHILDREN[1]: "j04-fresh-73m-500m",
}
REPEAT = "s-repeat"
PLAN = ROOT / "audit" / "repeat-recipe.json"
PROOF = ROOT / "audit" / "repeat-recipe-verified.json"


def outline(mix, decision):
    """Copy both chains from the chosen joint model. Neither specialist may be reselected."""
    base = mix["base"]
    ensure(base in PARENTS and decision["base"] == base and mix["weight"] in joint.WEIGHTS, "invalid blend")
    rows = {r["name"]: r for r in decision["rows"]}
    stages = []
    first = trajectory.BASE
    for name in [first] if base == first else [first, base]:
        stages.append(
            dict(
                name=PARENTS[name],
                method="pretrain",
                original=name,
                parent=None if name == first else PARENTS[first],
                original_parent=None if name == first else first,
            )
        )
    components = {}
    for task in ("science", "math"):
        source = mix[task + "_source"]
        ensure(decision["selection"][task] == source, "specialist changed")
        chain = rows[source]["lineage"].split(" / ")
        ensure(chain[-1] == source and len(chain) == len(set(chain)), "bad chain")
        original_parent, parent = base, PARENTS[base]
        for index, name in enumerate(chain, 1):
            row = rows[name]
            ensure(row["eligible"] and row["lineage"].split(" / ") == chain[:index], "incorrect ancestry")
            allowed = ("science",) if task == "science" else ("math", "rloo")
            ensure(row["method"] in allowed, "unsupported method")
            target = f"s-{task}-{index}"
            stages.append(
                dict(
                    name=target,
                    original=name,
                    parent=parent,
                    original_parent=original_parent,
                    method=row["method"],
                )
            )
            original_parent, parent = name, target
        components[parent] = mix["weight"] if task == "science" else 1.0
    stages.append(
        dict(
            name=REPEAT,
            original=mix["name"],
            method="blend",
            parent=PARENTS[base],
            original_parent=base,
            components=components,
        )
    )
    return stages


def command(stage):
    src, target = stage["original"], stage["name"]
    if stage["method"] == "pretrain":
        opts = read(run_dir(src) / "training.json")["args"]
        ensure(
            opts["seed"] == opts["data_seed"] == 1337 and opts["start_from"] == stage["original_parent"],
            "initial seed or parent",
        )
        ensure(
            opts["compile"] and opts["dynamic_muon"] and opts["pack_projections"] and opts["route_kernel"],
            "pretraining path",
        )
        args = [
            "-m",
            "climb.pretrain",
            "--name",
            target,
            "--seed",
            "7331",
            "--group",
            "repeat-selected",
            "--dynamic-muon",
            "--pack-projections",
            "--route-kernel",
        ]
        for key in (
            "recipe",
            "tokens",
            "data_seed",
            "micro",
            "attn_res_blocks",
            "lr",
            "muon_lr",
            "cooldown",
            "warmup",
            "save_every",
            "eval_every",
        ):
            args.extend(["--" + key.replace("_", "-"), str(opts[key])])
        if stage["parent"]:
            args.extend(["--start-from", stage["parent"]])
        return args
    if stage["method"] == "blend":
        args = ["-m", "climb.blend", "--name", target, "--base", stage["parent"]]
        for name, weight in stage["components"].items():
            args.extend(["--component", f"{name}={weight}"])
        return args
    return transfer.options(stage, transfer.config(src))


def repeat_plan(decision):
    winner = decision["roles"]["choices"]["scratch"]
    ensure(winner == decision["roles"]["math"]["scratch"], "different primary models")
    choices = [r for r in decision["scratch"] if r["combined"]["name"] == winner]
    ensure(len(choices) == 1, "unknown scratch winner")
    selected = choices[0]
    mix = selected["combined"]
    source = ROOT / "audit" / "shortlist" / (mix["base"] + ".json")
    ensure(digest(source) == selected["shortlist"], "changed original shortlist")
    steps = outline(mix, read(source))
    for item in steps:
        path = run_dir(item["original"])
        item.update(
            args=command(item),
            config=digest(path / "run.json"),
            weights=read(path / "complete.json")["checkpoint_sha256"],
        )
    return dict(
        primary=winner,
        repeat=REPEAT,
        coefficient=mix["weight"],
        base=mix["base"],
        finalists=digest(finalists.DEST),
        seed=7331,
        data_seed=1337,
        stages=steps,
    )


def match_configs(stage, before, after):
    if stage["method"] == "pretrain":
        a, b = before.copy(), after.copy()
        ensure(a.pop("seed") == a["data_seed"] == 1337 and b.pop("seed") == 7331, "wrong initialization")
        for row, k in [(a, "original_parent"), (b, "parent")]:
            ensure(row.pop("initial", {}).get("source") == stage[k], "wrong pretraining parent")
        ensure(a == b, "changed pretraining recipe")
    else:
        ensure(
            before["method"] == after["method"] == stage["method"]
            and transfer.signature(before, stage["original_parent"])
            == transfer.signature(after, stage["parent"]),
            "changed task settings",
        )


def schedule(method, left, right):
    """Compare exposure and rate on every update. Policy answers are sampled afresh."""
    fields = ["progress/step", "progress/fraction", "optim/lr"]
    if method == "pretrain":
        fields.extend(["progress/phase", "progress/tokens", "train/labels", "optim/muon_lr"])
    elif method == "rloo":
        fields.append("progress/groups")
    else:
        fields.extend(["progress/epoch", "progress/tokens", "progress/labels", "train/batch_examples"])
        if any("progress/replay_positions" in r for run in (left, right) for r in run):
            fields.extend(["progress/replay_positions", "progress/replay_targets"])
    ensure(len(left) == len(right) > 0, "different steps")
    for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
        ensure(
            x["progress/step"] == i and all(k in x and k in y and x[k] == y[k] for k in fields),
            f"changed schedule on update {i}",
        )
    return len(left)


def compare_stage(stage):
    from climb.arithmetic_ladder import history

    paths = [run_dir(stage[k]) for k in ("original", "name")]
    records = [
        ledger.entry(p, ROOT / "audit" / "runs" / (p.name + "-online.json"), weights=True) for p in paths
    ]
    x, y = records
    ensure(x["checkpoint"] == stage["weights"] != y["checkpoint"], "identical or changed weights")
    ensure(x["status"] == y["status"] == "matched" and x["run_id"] != y["run_id"], "unverified history")
    configs = [transfer.config(p.name) for p in paths]
    match_configs(stage, *configs)
    for cfg, k in zip(configs, ("original_parent", "parent"), strict=True):
        if stage[k]:
            ensure(
                cfg["initial"]["sha256"] == read(run_dir(stage[k]) / "complete.json")["checkpoint_sha256"],
                "invalid parent",
            )
    count = schedule(stage["method"], *(history(p.name) for p in paths))
    ensure(count == x["steps"] == y["steps"], "step count")
    return dict(
        name=y["name"],
        original=x["name"],
        sha256=y["checkpoint"],
        original_sha256=x["checkpoint"],
        steps=count,
        method=stage["method"],
        labels=y["labels"],
        tokens=y["tokens"],
        original_seconds=x["active_s"],
        seconds=y["active_s"],
    )


def confirm(plan):
    rows = [compare_stage(s) for s in plan["stages"][:-1]]
    blend = plan["stages"][-1]
    row = joint.read_model(REPEAT)
    ensure(
        row["base"] == blend["parent"]
        and row["weight"] == plan["coefficient"]
        and {row["math_source"]: 1.0, row["science_source"]: row["weight"]} == blend["components"],
        "wrong blend",
    )
    saved = read(finalists.DEST)
    primary = next(r["combined"] for r in saved["scratch"] if r["combined"]["name"] == plan["primary"])
    ensure(
        primary["sha256"] == blend["weights"] and row["parameters"] == primary["parameters"] == 72_945_683,
        "wrong original",
    )
    if selection.LOCAL.is_file():
        roles = read(selection.LOCAL)["roles"]
        for suite in ("choices", "math"):
            ensure(
                roles[suite]["scratch"] == primary["name"]
                and roles[suite]["scratch_repeat"] == row["name"],
                "wrong test role",
            )
    return dict(plan=digest(PLAN), primary=primary, repeat=row, history=rows)


def commit(path, record):
    if path.exists():
        ensure(read(path) == record, "record changed")
    else:
        ensure(
            not selection.LOCAL.exists() and not selection.test_runs(), "official scores must remain sealed"
        )
        write_json(path, record)
    print(path.name, digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--save", action="store_true")
    group.add_argument("--run")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--expect", help="Committed SHA-256 of repeat-recipe.json")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume requires a training stage")
    decision = read(finalists.DEST)
    if args.save or args.check:
        ensure(decision == finalists.decide(), "development choice changed")
    plan = repeat_plan(decision)
    if args.save:
        ensure(
            not any((ROOT / "runs" / s["name"] / "run.json").exists() for s in plan["stages"]),
            "must commit plan before training",
        )
        commit(PLAN, plan)
        for s in plan["stages"]:
            print(s["original"], "to", s["name"], shlex.join(["python", *s["args"]]))
        return
    ensure(digest(PLAN) == args.expect and read(PLAN) == plan, "uncommitted recipe")
    if args.check:
        commit(PROOF, confirm(plan))
        return
    ensure(not selection.LOCAL.exists() and not selection.test_runs(), "training after freeze")
    stage = next((s for s in plan["stages"] if s["name"] == args.run), None)
    ensure(stage is not None, "unexpected stage")
    cmd = stage["args"].copy()
    if args.resume:
        ensure(stage["method"] in ("pretrain", "science", "math"), "stage cannot resume")
        cmd.append("--resume")
    subprocess.run([sys.executable, *cmd], check=True)


if __name__ == "__main__":
    main()
