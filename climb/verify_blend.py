"""Replay a weighted sum of checkpoint changes on CPU and check all saved tensors."""

import argparse
import json

import torch

from climb.blend import combine, require_ancestor
from climb.checkpoint import load_model, run_dir
from climb.fetch import ROOT, SOURCES, digest
from climb.runtime import nparams, write_json
from climb.verify import ensure, read
from climb.verify_eval import check_remote, inspect_metrics


def restore(reference):
    key = reference["source"]
    model, ref = load_model("released" if key == SOURCES["released"]["repo"] else key, device="cpu")
    ensure(ref == reference, f"changed component {key}")
    return model


def identical(expected, result):
    a, b = expected.state_dict(), result.state_dict()
    ensure(a.keys() == b.keys(), "unexpected parameters or buffers")
    for key, tensor in a.items():
        ensure(tensor.dtype == b[key].dtype and torch.equal(tensor, b[key]), f"changed tensor {key}")
    ensure(0 < nparams(result) == nparams(expected) < 100_000_000, "parameter budget")
    return len(a)


def verify(name, online=False):
    folder = run_dir(name)
    run = read(folder / "run.json")
    cfg = run["config"]
    card = read(folder / "complete.json")
    ensure(all(card[key] == value for key, value in cfg.items()), "blend setup changed")
    ensure(cfg["base"] == card["source"], "base mismatch")
    model, ref = load_model(name, device="cpu")
    ensure(ref["stage"] == "blend" and ref["step"] == 0, "incorrect stage")
    ensure(cfg["parameters"] == nparams(model), "parameter count")
    expected = restore(cfg["base"])
    seen = {cfg["base"]["sha256"]}
    components = []
    for item in cfg["components"]:
        source = item["checkpoint"]
        require_ancestor(cfg["base"]["sha256"], source)
        ensure(source["sha256"] not in seen, "component repeated")
        seen.add(source["sha256"])
        components.append((item["weight"], restore(source)))
    metrics = combine(expected, components)
    count = identical(expected, model)
    journal = folder / "metrics.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    ensure(len(rows) == 1 and rows[0].keys() == set(metrics) | {"utc"}, "invalid blend history")
    ensure(card["metrics"].keys() == metrics.keys(), "missing blend metric")
    inspect_metrics(card["metrics"], metrics)
    inspect_metrics(rows[0], metrics)
    record = dict(
        name=name,
        tensors=count,
        sha256=ref["sha256"],
        metrics=digest(journal),
        config=digest(folder / "run.json"),
        parents=sorted(seen),
    )
    if online:
        record["wandb"] = check_remote(run, metrics)
    where = ROOT / "audit" / "blends"
    where.mkdir(exist_ok=True, parents=True)
    write_json(where / (name + ("-online" if online else "") + ".json"), record)
    print(name, count, "identical tensors", record.get("wandb", {}))
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--online", action="store_true")
    args = ap.parse_args()
    for item in args.models:
        verify(item, args.online)
