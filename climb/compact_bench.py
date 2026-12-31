"""Replay verified online answer lengths and prefixes to time four ways of generating them."""

import argparse
import json
import time
from urllib.parse import urlsplit

import numpy as np
import torch

from climb.checkpoint import load_model, run_dir
from climb.compact import CompactDecoder, slots
from climb.fetch import ROOT, digest, raw_path
from climb.math_eval import STOPS
from climb.policy_data import PAD, question_groups, unpack
from climb.policy_stats import history
from climb.runtime import Journal, revision, write_json
from climb.verify import config_match, ensure, read
from climb.verify_eval import inspect_metrics

CASES = ("bf16_fixed", "bf16_shrink", "fp8_fixed", "fp8_shrink")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
WARM = 4


def order(i):
    return [CASES[k] for k in ORDERS[i % 4]]


def workload(source, rounds):
    folder = run_dir(source)
    run, rows = history(folder)
    cfg = run["config"]
    ensure(
        cfg["initial"]["sha256"] == digest(raw_path("released") / "model.safetensors"),
        "expected public parent",
    )
    ensure(
        cfg["width"] * cfg["draws"] == 512 and cfg["limit"] == 320 and cfg["capacity"] == 512,
        "wrong workload",
    )
    ensure(
        cfg["cache"] == "bf16" and rounds >= 4 and rounds % 4 == 0 and WARM + rounds <= len(rows),
        "bad counts",
    )
    _, groups, info = question_groups(cfg["pools"], cfg["count"], cfg["width"], cfg["seed"], 192, cfg["epochs"])
    ensure(info["prompt_hash"] == cfg["prompt_hash"], "different prompts")
    path = folder / "actions.u16"
    proof = read(ROOT / "audit" / "runs" / (source + "-online.json"))
    ensure(proof["actions"] == digest(path), "archive changed")
    stored = np.memmap(path, dtype="<u2", mode="r").reshape(len(rows), 512, 320)
    dataset = []
    for step, group in enumerate(groups[: WARM + rounds]):
        prompts = [entry[0] for entry in group for _ in range(cfg["draws"])]
        answers = unpack(stored[step])
        lengths = list(map(len, answers))
        ensure(
            sum(lengths) == rows[step]["rollout/generated"]
            and slots(lengths, 512) == rows[step]["rollout/slots"],
            "bad archive",
        )
        dataset.append((prompts, answers, np.where(stored[step] == PAD, 0, stored[step]).T.copy(), lengths))
    return dataset, dict(
        source=source,
        rounds=rounds,
        warmup=WARM,
        seed=cfg["seed"],
        parent=cfg["initial"]["sha256"],
        actions=proof["actions"],
        prompt_hash=info["prompt_hash"],
    )


def stats(rows, data):
    ensure(len(rows) == len(data) - WARM and rows, "sample count")
    for i, r in enumerate(rows):
        lengths = data[i + WARM][-1]
        ensure(r["replay/step"] == i + 1 and r["replay/tokens"] == sum(lengths), "workload mismatch")
        for j, key in enumerate(order(i)):
            expected = slots(lengths, 32 if "shrink" in key else 512)
            ensure(
                r[key + "/order"] == j + 1 and r[key + "/slots"] == expected and r[key + "/seconds"] > 0,
                "timing record",
            )
    result = {}
    total = sum(r["replay/tokens"] for r in rows)
    result["total/tokens"] = total
    for key in CASES:
        seconds = sum(r[key + "/seconds"] for r in rows)
        capacity = sum(r[key + "/slots"] for r in rows)
        result[key + "/elapsed"] = seconds
        result[key + "/tps"] = total / seconds
        result[key + "/useful"] = total / capacity
    for typ in ("bf16", "fp8"):
        a, b = typ + "_fixed", typ + "_shrink"
        result[typ + "/gain"] = result[b + "/tps"] / result[a + "/tps"] - 1
        result[typ + "/wins"] = sum(r[b + "/seconds"] < r[a + "/seconds"] for r in rows)
    for kind in ("fixed", "shrink"):
        result[kind + "/fp8_gain"] = result["fp8_" + kind + "/tps"] / result["bf16_" + kind + "/tps"] - 1
    return result


def run(a):
    folder = run_dir(a.name)
    if folder.exists():
        raise FileExistsError(folder)
    data, cfg = workload(a.source, a.rounds)
    model, _ = load_model("released")
    model.eval().requires_grad_(False).bfloat16()
    torch.manual_seed(cfg["seed"])
    cfg.update(
        commit=revision(),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        minimum=32,
        temperature=1.0,
        batch=512,
        capacity=512,
        limit=320,
        precision="BF16",
        parent_mode="frozen",
    )
    log = Journal(folder, cfg, "benchmark", group="online-replay", mode=a.wandb)
    try:
        decoders = {
            key: CompactDecoder(
                model,
                512,
                512,
                fp8=key.startswith("fp8"),
                minimum=32 if "shrink" in key else 512,
                graph=True,
                stops=STOPS,
                temperature=1.0,
            )
            for key in CASES
        }
        rows = []
        for i, (prompts, answers, ids, lengths) in enumerate(data):
            forced = (
                torch.as_tensor(ids, dtype=torch.long, device="cuda"),
                torch.tensor(lengths, device="cuda"),
            )
            row = {"replay/step": i + 1 - WARM, "replay/tokens": sum(lengths)}
            for j, key in enumerate(order(i - WARM), 1):
                dec = decoders[key]
                torch.cuda.synchronize()
                t = time.perf_counter()
                generated = dec.generate(prompts, 320, include_stop=True, replay=forced)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t
                ensure(generated == answers, "answer order changed")
                ensure(dec.last_slots == slots(lengths, dec.minimum), "unequal work")
                row.update({key + "/order": j, key + "/seconds": elapsed, key + "/slots": dec.last_slots})
            if i >= WARM:
                log.log(row)
                rows.append(row)
            else:
                print("warmup", i + 1, flush=True)
                if i + 1 == WARM:
                    ensure(
                        all(d.graph is not None for c in decoders.values() for d in c.decoders.values()),
                        "warmup did not visit every width",
                    )
        final = stats(rows, data)
        log.log(final)
        write_json(
            folder / "complete.json",
            dict(config=cfg, summary=final, peak=torch.cuda.max_memory_allocated() / 2**30),
        )
    except BaseException:
        log.close(1)
        raise
    log.close()


def verify(name, online):
    folder = run_dir(name)
    run = read(folder / "run.json")
    cfg = run["config"]
    data, desc = workload(cfg["source"], cfg["rounds"])
    result = read(folder / "complete.json")
    ensure(
        cfg == result["config"] and cfg["minimum"] == 32 and all(cfg[k] == v for k, v in desc.items()),
        "config or workload",
    )
    journal = folder / "metrics.jsonl"
    rows = list(map(json.loads, journal.read_text().splitlines()))
    computed = stats(rows[:-1], data)
    inspect_metrics(rows[-1], computed)
    inspect_metrics(result["summary"], computed)
    if online:
        import wandb

        parts = urlsplit(run["url"]).path.rstrip("/").split("/")
        ensure(parts[-2:] == ["runs", run["id"]], "W&B identity")
        obj = wandb.Api(timeout=45).run("/".join([*parts[-4:-2], run["id"]]))
        ensure(obj.state == "finished", "run state")
        config_match(cfg, obj.config)
        history = list(obj.scan_history(keys=[k for k in rows[0] if k != "utc"]))
        ensure(len(history) == len(data) - WARM, "server count")
        for record, remote in zip(rows[:-1], history, strict=True):
            inspect_metrics(remote, {k: v for k, v in record.items() if k != "utc"})
        inspect_metrics(obj.summary, computed)
    suffix = "-online" if online else ""
    target = ROOT / "audit" / "compact"
    target.mkdir(exist_ok=True, parents=True)
    write_json(
        target / (name + suffix + ".json"),
        dict(
            name=name,
            url=run["url"],
            config=cfg,
            metrics=digest(journal),
            summary=computed,
            matched=len(data) - WARM if online else 0,
        ),
    )
    print(name, computed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--source", default="r-online-bf16")
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--wandb", choices=["online", "disabled", "offline"], default="online")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    if args.verify:
        verify(args.name, args.online)
    else:
        run(args)
