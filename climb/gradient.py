"""Attribute a batch gradient to its largest document. Never step an optimizer."""

import argparse
import math

import torch
import torch.nn.functional as F

from climb.architecture import PilotConfig, architecture
from climb.checkpoint import run_dir
from climb.fetch import digest
from climb.pretrain import masks, step_batch, training_execution
from climb.repetition import boundaries
from climb.report import journal
from climb.runtime import Journal, nparams, revision, write_json
from climb.spikes import AUDIT, CONTROL, FOCAL, RUNS, WIDTH, input_data, largest
from climb.verify import ensure, read
from climb.verify_eval import check_remote

SOURCES = {"g08": RUNS[-2], "g09": RUNS[-1]}
MICRO = 16


def groups(y, offset, start, end):
    """Map labels to the offset of the predicted token. The EOS token belongs to its document."""
    ensure(start < end, "invalid document")
    labels = torch.arange(offset + 1, offset + 1 + y.numel(), device=y.device).view_as(y)
    inside = (labels >= start) & (labels < end)
    return y, y.masked_fill(~inside, -100), y.masked_fill(inside, -100)


def alignment(total, main, rest):
    """Return angles and errors between gradients, using the same normalization throughout."""
    ensure(total.ndim == 1 and total.shape == main.shape == rest.shape, "incompatible vectors")
    # For a 73M-element CPU vector, separate float32 norm and dot reductions
    # can even violate Cauchy-Schwarz. Promote before multiplying. Use blocks
    # to avoid duplicating all three full vectors in double precision.
    pieces = []
    chunks = (x.detach().split(1 << 20) for x in (total, main, rest))
    for block in zip(*chunks, strict=True):
        t, left, right = (x.double() for x in block)
        error = t - left - right
        pairs = ((t, t), (left, left), (right, right), (left, right), (t, left), (error, error))
        pieces.append([float(x.dot(y)) for x, y in pairs])
    n2, a2, b2, cross, projected, error2 = (math.fsum(x) for x in zip(*pieces, strict=True))
    full, a, b = map(math.sqrt, (n2, a2, b2))
    ensure(min(full, a, b) > 0 and all(map(math.isfinite, [full, a, b])), "degenerate gradient")
    return dict(
        norm=full,
        main=a,
        remaining=b,
        cosine=cross / (a * b),
        projection=projected / n2,
        residual=math.sqrt(error2 / n2),
    )


def plan(variant):
    return (
        [(750, i) for i in sorted((*FOCAL, *CONTROL))] if variant == "g08" else [(i - 1, i) for i in FOCAL]
    )


def checkpoint(variant, step):
    name = SOURCES[variant]
    frozen = run_dir(f"snapshot-{name}-{step:04d}") / "latest.pt"
    if variant == "g08" and not frozen.exists():
        return AUDIT / "g08-pre.pt"
    return frozen


def state(variant, step, meta):
    parent = run_dir(SOURCES[variant])
    card = read(parent / "run.json")
    p = checkpoint(variant, step)
    checksum = digest(p)
    cfg = card["config"]
    s = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
    row = journal(parent)[step - 1]
    ensure(
        s["step"] == row["progress/step"] == step and not s["complete"] and s["stage"] == "pretrain",
        "checkpoint step",
    )
    ensure(s["tokens_seen"] == row["progress/tokens"] == step * WIDTH, "checkpoint cursor")
    ensure(s["metrics"]["sha256_data"] == meta["sha256"] == cfg["data_hash"], "checkpoint stream")
    ensure(
        all(row.get(k) == v for k, v in s["metrics"].items() if k != "sha256_data"), "checkpoint history"
    )
    ensure(s["config"] == read(parent / "training.json")["config"], "checkpoint config")
    ensure(cfg["context"] == 2048 and cfg["micro"] == MICRO and cfg["compile"], "execution")
    return s, dict(sha256=checksum, step=step, parent=parent.name, run_id=card["id"])


def partition(tokens, edges, step, content, device):
    offset = (step - 1) * WIDTH
    _, _, i = largest(edges, offset, offset + WIDTH)
    x, y, n, labels = step_batch(tokens, offset, WIDTH, 2048, MICRO, device)
    ensure(
        n == WIDTH and content["step"] == step and content["top"] == i and content["labels"] == labels,
        "input alignment",
    )
    ys = groups(y, offset, int(edges[i]), int(edges[i + 1]))
    counts = [int(t.ne(-100).sum()) for t in ys]
    ensure(labels == counts[0] == sum(counts[1:]) and min(counts) > 0, "incomplete split")
    return x, ys, counts


def measure(model, loss_sum, x, y, denominator):
    """Keep the original input tensor, attention rule, 16x4 microbatch and denominator."""
    model.zero_grad(set_to_none=True)
    total = torch.zeros((), device=x.device)
    for xb, yb in zip(x, y, strict=True):
        bm = masks(xb, model.cfg.sliding_window)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_sum(xb, yb, bm) / denominator
        loss.backward()
        total += loss.detach()
    vector = (
        torch.nn.utils.parameters_to_vector([p.grad for p in model.parameters() if p.grad is not None])
        .detach()
        .cpu()
    )
    ensure(vector.numel() == nparams(model), "missing gradients")
    model.zero_grad(set_to_none=True)
    return float(total), vector


def numbers(counts, losses, vectors, observed):
    stats = alignment(*vectors)
    count, a, b = counts
    mean, doc, rest = losses
    ensure(count == a + b and a > 0 and b > 0, "counts")
    ensure(math.isclose(mean, doc + rest, rel_tol=1e-4), "unmatched losses")
    return dict(
        labels=count,
        main_labels=a,
        remaining_labels=b,
        loss=mean,
        main_mean_loss=doc * count / a,
        remaining_mean_loss=rest * count / b,
        main_mean_norm=stats["main"] * count / a,
        remaining_mean_norm=stats["remaining"] * count / b,
        training_norm=observed["optim/grad_norm"],
        training_loss=observed["train/loss"],
        **stats,
    )


def setup(variant, meta):
    parent = run_dir(SOURCES[variant])
    info = read(parent / "run.json")["config"]
    states = {str(s): state(variant, s, meta)[1] for s in sorted({s for s, _ in plan(variant)})}
    return dict(
        data_hash=meta["sha256"],
        dataset_stats=digest(AUDIT / "inputs.json"),
        checkpoints=states,
        route_kernel=bool(info.get("route_kernel")),
        pack_projections=bool(info.get("pack_projections")),
        reduction="chunked CPU float64",
        micro=MICRO,
        positions=WIDTH,
        steps=[step for _, step in plan(variant)],
    )


def run(variant):
    tokens, meta = input_data()
    edges = boundaries(tokens)
    batches = read(AUDIT / "inputs.json")
    ensure(batches["sha256"] == meta["sha256"], "content hash")
    cfg = setup(variant, meta)
    parent = run_dir(SOURCES[variant])
    logs = journal(parent)
    folder = run_dir(variant + "-gradient-f64")
    s, _ = state(variant, plan(variant)[0][0], meta)
    torch.manual_seed(1337)
    torch.set_float32_matmul_precision("high")
    model = architecture(PilotConfig(**s["config"])).cuda()
    training_execution(model, pack_projections=cfg["pack_projections"], route_kernel=cfg["route_kernel"])
    model.train()

    def original(x, y, bm):
        logits = model(x, block_masks=bm)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")

    fn = torch.compile(original, dynamic=False)
    tracker = Journal(folder, cfg, "gradient-diagnostic", group="data-audit")
    result = {}
    loaded = None
    try:
        for step, i in plan(variant):
            if loaded != step:
                s, record = state(variant, step, meta)
                ensure(record == cfg["checkpoints"][str(step)], "changed snapshot")
                model.load_state_dict(s["model"], strict=True)
                loaded = step
            x, ys, counts = partition(tokens, edges, i, batches["rows"][i - 1], "cuda")
            parts = [measure(model, fn, x, y, counts[0]) for y in ys]
            losses, vectors = zip(*parts, strict=True)
            metrics = numbers(counts, losses, vectors, logs[i - 1])
            result[str(i)] = metrics
            tracker.log({f"batch_{i}/{key}": value for key, value in metrics.items()})
            del parts, vectors
        write_json(folder / "complete.json", dict(config=cfg, commit=revision(), results=result))
    except BaseException:
        tracker.close(1)
        raise
    tracker.close()


def verify(variant):
    tokens, meta = input_data()
    edges = boundaries(tokens)
    content = read(AUDIT / "inputs.json")["rows"]
    folder = run_dir(variant + "-gradient-f64")
    card = read(folder / "run.json")
    data = read(folder / "complete.json")
    cfg = setup(variant, meta)
    ensure(data["config"] == card["config"] == cfg, "metadata")
    local = journal(folder)
    logs = journal(run_dir(SOURCES[variant]))
    ensure(len(local) == len(data["results"]) == len(plan(variant)), "replay count")
    metrics = {}
    for row, (step, i) in zip(local, plan(variant), strict=True):
        v = data["results"][str(i)]
        _, _, counts = partition(tokens, edges, i, content[i - 1], "cpu")
        ensure(counts == [v[k] for k in ("labels", "main_labels", "remaining_labels")], "label counts")
        ensure(
            v["training_norm"] == logs[i - 1]["optim/grad_norm"]
            and v["training_loss"] == logs[i - 1]["train/loss"],
            "recorded gradient",
        )
        ensure(
            math.isclose(
                v["loss"],
                (v["main_mean_loss"] * counts[1] + v["remaining_mean_loss"] * counts[2]) / counts[0],
                rel_tol=0.0001,
            ),
            "mean loss",
        )
        for part, n in zip(("main", "remaining"), counts[1:], strict=True):
            ensure(math.isclose(v[part], v[part + "_mean_norm"] * n / counts[0]), "scaled norms")
        ensure(-1 - 1e-10 <= v["cosine"] <= 1 + 1e-10 and 0 <= v["residual"] < 0.05, "gradient linearity")
        ensure(abs(v["projection"]) <= v["main"] / v["norm"] + 1e-10, "gradient projection bound")
        # A dot B follows from the three lengths up to the measured BF16 residual.
        composed = math.hypot(
            v["main"] + v["cosine"] * v["remaining"],
            math.sqrt(max(0.0, 1 - v["cosine"] ** 2)) * v["remaining"],
        )
        ensure(abs(composed / v["norm"] - 1) <= v["residual"] + 1e-10, "inconsistent norm")
        if step == i - 1:
            ensure(
                math.isclose(v["norm"], v["training_norm"], rel_tol=0.05)
                and math.isclose(v["loss"], v["training_loss"], rel_tol=0.005),
                "pre-step gradient replay",
            )
        expected = {f"batch_{i}/{k}": x for k, x in v.items()}
        ensure(expected == {k: x for k, x in row.items() if k != "utc"}, "journal")
        metrics.update(expected)
    proof = check_remote(card, metrics)
    write_json(
        AUDIT / (folder.name + "-online.json"),
        dict(wandb=proof, sha256=digest(folder / "complete.json"), run=digest(folder / "run.json")),
    )
    print(folder.name, proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=SOURCES)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else run)(args.variant)
