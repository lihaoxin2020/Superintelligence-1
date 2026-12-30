"""Shared evaluation and durable telemetry for the single-GPU experiments."""
import json
import math
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import torch
from torch.nn import functional as F

from climb.architecture import PilotConfig
from climb.fetch import ROOT, SOURCES, digest, raw_path
from model import Model

EOS = 32000
DEV = ("wikitext", "fineweb_edu", "finemath", "stackv2_edu")
PROJECT = os.environ.get("WANDB_PROJECT", "sub100m-climb")
UPSTREAM = "cd0e9bb6bffad345aae6ae4706d60a5a46ff9880"


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def experiment_config(**changes):
    overrides = dict(
        attn_res_blocks=0,
        total_tokens=500_000_000,
        micro_batch_size=8,
        grad_accum_steps=8,
        warmup_steps=100,
    )
    overrides.update(changes)
    return PilotConfig(**overrides)


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def released_model(device="cuda"):
    from safetensors.torch import load_file

    cfg = experiment_config()
    raw = load_file(raw_path("released") / "model.safetensors")
    state = {k.removeprefix("inner."): v for k, v in raw.items()}
    if cfg.tie_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["tok_emb.weight"]
    model = Model(cfg)
    model.load_state_dict(state, strict=True)
    assert nparams(model) == 72_903_699
    return model.to(device).eval()


def dev_data():
    return {key: np.fromfile(ROOT / "corpus" / "dev" / f"{key}.u16", dtype="<u2") for key in DEV}


def dev_ids():
    return {k: digest(ROOT / "corpus" / "dev" / f"{k}.u16") for k in DEV}


@torch.no_grad()
def evaluate(model, data, limit=None, batch=4):
    """Token-weighted CE, in nats, with document attention and loss boundaries."""
    device = next(model.parameters()).device
    seq = model.cfg.max_seq_len
    was_training = model.training
    model.eval()
    metrics = {}
    for name, buf in data.items():
        n = (len(buf) - 1) // seq
        if limit is not None:
            n = min(n, limit)
        if n < 1:
            raise ValueError(f"{name}: holdout too short")
        x = torch.as_tensor(buf[: n * seq + 1].astype(np.int64), device=device)
        total = torch.zeros((), device=device, dtype=torch.float64)
        count = torch.zeros((), device=device, dtype=torch.int64)
        for offset in range(0, n * seq, batch * seq):
            window = x[offset : offset + batch * seq + 1]
            ids = window[:-1].view(-1, seq)
            targets = window[1:].view(-1, seq).masked_fill(ids == EOS, -100)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids, eos_token_id=EOS)
                total += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
                count += targets.ne(-100).sum()
            del logits
        loss = (total / count).item()
        if not math.isfinite(loss):
            raise ValueError(f"{name}: nonfinite validation loss")
        metrics[f"val/{name}_loss"] = loss
        metrics[f"ppl/{name}"] = math.exp(loss)
    metrics["val/mean_loss"] = sum(v for k, v in metrics.items() if k.startswith("val/")) / len(data)
    model.train(was_training)
    return metrics


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


class Journal:
    """Persist metrics locally before sending to W&B. Never upload examples or weights."""

    def __init__(self, folder, config, job, mode="online", group="p500", resume=False):
        import wandb

        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        idfile = folder / "run.json"
        if idfile.exists():
            prior = json.loads(idfile.read_text())
            if not resume:
                raise FileExistsError(f"run exists: {folder}; resume it or use a fresh name")
            if prior["config"] != config:
                raise ValueError("Refusing to resume with different configuration or data")
            uid = prior["id"]
        else:
            uid = uuid.uuid4().hex[:12]
        settings = wandb.Settings(disable_code=True, disable_git=True, console="off")
        self.run = wandb.init(
            project=PROJECT,
            name=folder.name,
            group=group,
            job_type=job,
            config=config,
            dir=str(folder),
            mode=mode,
            save_code=False,
            settings=settings,
            id=uid,
            resume="allow" if mode == "online" else None,
        )
        self.run.define_metric("progress/tokens")
        for key in ("train/*", "val/*", "ppl/*", "speed/*", "optim/*"):
            self.run.define_metric(key, step_metric="progress/tokens")
        link = self.run.url if mode == "online" else None
        write_json(idfile, dict(id=uid, url=link, config=config))
        print("run", link or folder.name, flush=True)

    def log(self, record):
        row = {"utc": datetime.now(timezone.utc).isoformat(), **record}
        with (self.folder / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.run.log(record)
        print(json.dumps(row, allow_nan=False), flush=True)

    def close(self, code=0):
        self.run.finish(exit_code=code)


def reference():
    model = released_model()
    info = dict(
        model=SOURCES["released"]["repo"],
        checkpoint=SOURCES["released"]["rev"],
        parameters=nparams(model),
        holdouts=dev_ids(),
        upstream=UPSTREAM,
        precision="bf16 autocast",
        stage="released post-training",
    )
    journal = Journal(ROOT / "runs" / "ref-si1-v1.1.0", info, "reference", group="reference")
    try:
        t = time.monotonic()
        vals = evaluate(model, dev_data())
        journal.log({**vals, "eval/seconds": time.monotonic() - t})
    except BaseException:
        journal.close(1)
        raise
    journal.close()


if __name__ == "__main__":
    reference()
