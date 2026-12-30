"""Record chosen checkpoints and evaluation settings before scoring any final test item."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from climb import choices, math_eval
from climb.checkpoint import run_dir
from climb.fetch import ROOT, SOURCES, digest, paths, raw_path
from climb.runtime import revision
from climb.verify import ensure, read

LOCAL = ROOT / "audit" / "selection.json"
CODE = Path(__file__).resolve().parent


def evaluator():
    """Identify the inputs to scoring. Gold labels are never included in this receipt."""
    return dict(
        choices=dict(
            version=choices.VERSION,
            batch_size=64,
            dtype="torch.bfloat16",
            files={k: digest(choices.corpus_file(k, choices.split_for(k, "test"))) for k in choices.TEST},
            splits={k: choices.split_for(k, "test") for k in choices.TEST},
            lm_tokenizer=SOURCES["released"]["rev"],
        ),
        math=dict(
            version=math_eval.VERSION,
            effort="medium",
            temperature=0,
            budget=512,
            batch=128,
            graph=True,
            gsm8k=digest(math_eval.gsm_path("test")),
            math500=digest(paths("math500")[0]),
            dtype="bfloat16",
            tokenizer=SOURCES["released"]["rev"],
        ),
        tokenizer_sha256=digest(raw_path("released") / "tokenizer.json"),
        scripts={
            str(k.relative_to(CODE.parent)): digest(k)
            for k in [
                *(
                    CODE / f"{f}.py"
                    for f in (
                        "choices",
                        "math_eval",
                        "decode",
                        "paired",
                        "architecture",
                        "checkpoint",
                        "runtime",
                    )
                ),
                *(CODE.parent / f for f in ("grpo.py", "model.py", "config.py")),
            ]
        },
    )


def key_of(ref):
    return "released" if ref["source"] == SOURCES["released"]["repo"] else ref["source"]


def lineage(name, nodes, active=frozenset()):
    if name in nodes:
        return nodes[name]
    ensure(name not in active, "cycle in checkpoint lineage")
    if name == "released":
        node = dict(
            kind="release",
            sha256=digest(raw_path("released") / "model.safetensors"),
            base=name,
            params=72_903_699,
            revision=SOURCES["released"]["rev"],
        )
    else:
        folder = run_dir(name)
        info = read(folder / "complete.json")
        cfg = read(folder / "run.json")["config"]
        checksum = digest(folder / "latest.pt")
        ensure(checksum == info["checkpoint_sha256"], "weights changed")
        node = dict(sha256=checksum, params=cfg["parameters"])
        if "source" not in info:
            node.update(kind="pretrain", base=name, tokens=info["progress/tokens"], stream=cfg["data_hash"])
        else:

            def follow(ref):
                parent = key_of(ref)
                sub = lineage(parent, nodes, active | {name})
                ensure(sub["sha256"] == ref["sha256"], "parent changed")
                return parent, sub["base"]

            source, base = follow(info["source"])
            node.update(parent=source, base=base)
            if cfg.get("recipe") in ("repeat", "fresh"):
                ensure(
                    nodes[source]["kind"] == "pretrain"
                    and nodes[source]["tokens"] == info["source"]["tokens"],
                    "unexpected continuation parent",
                )
                ensure(cfg["initial"] == info["source"] and cfg["reset_optimizers"], "continuation origin")
                node.update(
                    kind="continuation",
                    stream=cfg["data_hash"],
                    recipe=cfg["recipe"],
                    layout=cfg["layout"],
                    tokens=nodes[source]["tokens"] + info["progress/tokens"],
                    positions=info["progress/tokens"],
                )
            elif "components" in info:
                components = {}
                for item in info["components"]:
                    key, origin = follow(item["checkpoint"])
                    ensure(origin == base, "incompatible ancestors in blend")
                    components[key] = item["weight"]
                node.update(kind="blend", components=components)
            else:
                node.update(
                    kind=cfg["method"],
                    pools=cfg["pools"],
                    lr=cfg["lr"],
                    positions=info["progress/tokens"],
                    labels=info["progress/labels"],
                    replay=info.get("progress/replay_positions", 0),
                )
                if cfg["method"] == "rloo":
                    node.update(
                        cache=cfg["cache"],
                        generated=info["progress/generated"],
                        groups=info["progress/groups"],
                        updates=info["progress/updates"],
                        actions=info["actions"],
                        prompts=cfg["prompt_hash"],
                    )
    ensure(0 < node["params"] < 100_000_000, "parameter limit")
    nodes[name] = node
    return node


def parse_roles(entries):
    """ROLE=NAME assigns an explicit role to each selected model for one suite."""
    result = {}
    for entry in entries:
        key, sep, name = entry.partition("=")
        if not key or not sep or key in result or not name:
            raise ValueError("use distinct nonempty role=name entries")
        run_dir(name)
        result[key] = name
    return result


def test_runs():
    candidates = []
    for p in (ROOT / "runs").glob("*/run.json"):
        cfg = read(p)["config"]
        if cfg.get("suite") == "test" and "evaluator" in cfg:
            candidates.append(p.parent.name)
    return sorted(candidates)


def plan(roles):
    nodes = {}
    expected = {}
    for suite, picks in roles.items():
        for name in picks.values():
            lineage(name, nodes)
            run = name + ("-math" if suite == "math" else "") + "-test"
            ensure(expected.get(run, (name, suite)) == (name, suite), "evaluation name collision")
            expected[run] = (name, suite)
    return dict(
        roles=roles,
        models=nodes,
        settings=evaluator(),
        runs={k: dict(model=name, suite=suite) for k, (name, suite) in expected.items()},
    )


def freeze(roles, out, preview=False):
    content = plan(roles)
    existing = test_runs()
    ensure(not existing, "test runs already present")
    if preview:
        print("Preview", len(content["models"]), "model records", len(content["runs"]), "evaluations")
        return content
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x") as stream:
        json.dump(
            dict(commit=revision(), utc=datetime.now(timezone.utc).isoformat(), **content),
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")
    print("Selected", digest(out), len(content["runs"]), "evaluations")
    return content


def check(out):
    record = read(out)
    for key, value in plan(record["roles"]).items():
        ensure(record[key] == value, f"selection field changed {key}")
    ensure(set(test_runs()) == set(record["runs"]), "missing or unexpected test runs")
    for name, pick in record["runs"].items():
        card = read(run_dir(name) / "complete.json")
        expected = record["models"][pick["model"]]["sha256"]
        ensure(card["model"]["sha256"] == expected and card["suite"] == "test", "wrong test checkpoint")
        for key, value in record["settings"][pick["suite"]].items():
            ensure(
                card["evaluator" if key == "version" else key] == value,
                f"changed settings for {name} {key}",
            )
        receipt = read(ROOT / "audit" / "evaluations" / (name + "-online.json"))
        ensure(
            receipt["sha256"] == expected and receipt["metrics"] == digest(run_dir(name) / "metrics.jsonl"),
            "evaluation audit is absent or outdated",
        )
        for task, checksum in receipt["predictions"].items():
            ensure(checksum == digest(run_dir(name) / (task + ".json")), "prediction files changed")
    print("Matched", len(record["runs"]), "evaluations", digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["preview", "freeze", "check"])
    p.add_argument("--choices", action="append", default=[])
    p.add_argument("--math", action="append", default=[])
    p.add_argument("--out", type=Path, default=LOCAL)
    args = p.parse_args()
    if args.operation == "check":
        check(args.out)
    else:
        roles = dict(choices=parse_roles(args.choices), math=parse_roles(args.math))
        if not any(roles.values()):
            p.error("specify at least one --choices or --math role=name")
        freeze(roles, args.out, preview=args.operation == "preview")
