"""Export compact vector figures from the same inputs as the offline dashboard."""
import argparse
import math
from html import escape
from pathlib import Path

from climb.report import assemble

INK = "#152F37"
GRAY = "#4D636B"
LINE = "#D5DEDD"
COLORS = ("#1B5898", "#BD451D", "#00795C", "#7542A5", "#7B5614", "#AA3260", "#477784")
W = 1080


class Figure:
    def __init__(self, height, title, subtitle):
        self.out = [
            f'<svg viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
            'xmlns="http://www.w3.org/2000/svg" role="img">',
            "<title>" + escape(title) + "</title><desc>" + escape(subtitle) + "</desc>",
            '<rect width="100%" height="100%" fill="#FCFCF8"/>',
        ]
        self.text(42, 52, title, 32, INK, 650)
        self.text(42, 85, subtitle, 19)

    def text(self, x, y, s, size=17, color=GRAY, weight=400, anchor="start"):
        self.out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash=""):
        d = f'stroke-dasharray="{dash}"' if dash else ""
        self.out.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}" {d}/>'
        )

    def dot(self, x, y, color, size=5):
        self.out.append(f'<circle cx="{x}" cy="{y}" r="{size}" fill="{color}"/>')

    def save(self, path):
        path.write_text("\n".join(self.out + ["</svg>"]) + "\n")


def shares(data, out):
    if not data["shares"]:
        return
    f = Figure(
        628,
        "A 1.55% document weight became 15.22% of tokens",
        "Six largest differences in the 500M-token baseline, by source.",
    )

    def x(value):
        return 273 + value * 1040

    for j in range(6):
        f.line(x(j / 10), 151, x(j / 10), 566)
        f.text(x(j / 10), 139, f"{10*j}%", 16, anchor="middle")
    f.text(927, 139, "Nominal", 17, COLORS[1], 650, "end")
    f.text(1034, 139, "Actual", 17, COLORS[0], 650, "end")
    for i, r in enumerate(data["shares"][:6]):
        y = 186 + i * 68
        f.text(42, y + 6, r["source"], 19, INK, 600)
        f.line(x(0), y, x(r["observed"]), y, COLORS[0], 18)
        f.line(x(r["target"]), y - 16, x(r["target"]), y + 16, COLORS[1], 4)
        f.text(927, y + 6, f"{100*r['target']:.2f}%", 18, COLORS[1], 600, "end")
        f.text(1034, y + 6, f"{100*r['observed']:.2f}%", 18, COLORS[0], 600, "end")
    f.line(42, 570, 1035, 570)
    f.text(
        42,
        603,
        "Nominal shares weight the two phase schedules 70/30. Token shares include end-of-document markers.",
    )
    f.save(out / "sampling.svg")


def throughput(data, out):
    if len(data["benches"]) != 4:
        return
    f = Figure(
        488,
        "Capturing the optimizer mattered more than batch size",
        "One RTX 4090, 131,072 tokens per update, 30 timed updates after four warmups.",
    )

    def x(v):
        return 313 + v * 0.00342

    f.text(42, 144, "Microbatch × accumulation", 16, GRAY, 600)
    f.text(853, 144, "Tokens/s", 16, GRAY, 600, "end")
    f.text(1034, 144, "Peak allocated", 16, GRAY, 600, "end")
    for i, r in enumerate(data["benches"]):
        y = 191 + i * 65
        color = COLORS[2] if r["captured"] else COLORS[0]
        f.text(42, y + 6, f"{r['micro']} × {r['accumulated']}", 19, INK, 600)
        f.text(131, y + 6, "CUDA graph" if r["captured"] else "Standard", 18, GRAY)
        f.line(x(0), y, x(r["tps"]), y, color, 23)
        f.text(x(r["tps"]) + 12, y + 6, f"{r['tps']:,.0f}", 19, color, 650)
        f.text(1034, y + 6, f"{r['gib']:.2f} GiB", 19, INK, 500, "end")
    f.line(42, 430, 1035, 430)
    f.text(
        42,
        462,
        "Timed steps include attention masks, forward and backward passes, gradient clipping and both optimizer updates.",
    )
    f.save(out / "throughput.svg")


def curves(data, out):
    runs = [
        r for r in data["experiments"] if r["complete"] and r["budget"] == 500_000_000 and r["seed"] == 1337
    ]
    if not runs:
        return
    runs = [r for r in runs if r["name"].split("-")[0] in ("a01", "b01", "c01")]
    if not runs:
        return
    f = Figure(
        634,
        "How fast did the models learn?",
        "Mean next-token loss across four held-out domains. Lower is better.",
    )
    ref = data["reference"]["mean"]
    low = math.floor((min(ref, min(v["mean"] for r in runs for v in r["val"])) - 0.04) * 10) / 10
    high = math.ceil((max(ref, max(v["mean"] for r in runs for v in r["val"])) + 0.02) * 10) / 10

    def x(v):
        return 104 + 870 * v / 5e8

    def y(v):
        return 519 - 338 * (v - low) / (high - low)

    for i, r in enumerate(runs):
        xpos = 48 + 198 * i
        label = r["name"].split("-")[0].upper()
        f.line(xpos, 132, xpos + 23, 132, COLORS[i], 4)
        f.text(xpos + 31, 138, f"{label}   {r['val'][-1]['mean']:.4f}", 18, COLORS[i], 650)
    for j in range(6):
        value = low + (high - low) * j / 5
        f.line(x(0), y(value), x(5e8), y(value))
        f.text(89, y(value) + 6, f"{value:.2f}", 17, GRAY, 400, "end")
        f.text(x(j * 1e8), 550, f"{100*j}M", 17, GRAY, 400, "middle")
    f.line(x(3.5e8), 174, x(3.5e8), 519, "#95A7A9", 2, "4 5")
    f.text(x(3.5e8) + 9, 207, "Phase 2", 16)
    f.line(x(0), y(ref), x(5e8), y(ref), GRAY, 2, "7 6")
    f.text(x(0) + 7, y(ref) - 8, f"Release {ref:.3f}", 17)
    for i, r in enumerate(runs):
        points = [(x(v["tokens"]), y(v["mean"])) for v in r["val"]]
        for p, q in zip(points, points[1:]):
            f.line(*p, *q, COLORS[i], 3)
        for p in points:
            f.dot(*p, COLORS[i])
    f.text(
        42,
        604,
        "Training tokens on the horizontal axis. The release was post-trained after 20B pretraining tokens.",
    )
    f.save(out / "loss.svg")


def routing(data, out):
    """Show the very same validation points on two horizontal scales."""
    names = ("b01-token-73m-500m", "d01-attnres-73m-500m")
    runs = {r["name"]: r for r in data["experiments"] if r["val"]}
    if not all(k in runs for k in names):
        return
    base, trial = (runs[k] for k in names)
    if base["data_hash"] != trial["data_hash"] or base["seed"] != trial["seed"]:
        raise ValueError("the routing comparison requires matched inputs and initialization seeds")
    done = base["complete"] and trial["complete"]
    subtitle = (
        "Mean held-out loss on identical data streams. Each point is one evaluation. Lower is better."
        if done
        else "In progress. The two panels use identical evaluations. Lower mean held-out loss is better."
    )
    f = Figure(657, "What does attention across layers cost?", subtitle)
    palette = (COLORS[1], COLORS[3])
    series = (base, trial)
    for i, label in enumerate(("B   Ordinary residuals", "D   Attention residuals")):
        x0 = 42 + 330 * i
        f.line(x0, 128, x0 + 34, 128, palette[i], 4)
        f.dot(x0 + 17, 128, palette[i], 5)
        f.text(x0 + 45, 135, label, 20, palette[i], 650)
    all_points = [v for r in series for v in r["val"]]
    bottom = math.floor((min(v["mean"] for v in all_points) - 0.015) * 5)
    top = math.ceil((max(v["mean"] for v in all_points) + 0.015) * 5)

    def y(value):
        return 535 - 320 * (value * 5 - bottom) / (top - bottom)

    for index, label in enumerate(("Input positions, millions", "Training minutes on one RTX 4090")):
        left = 96 + 519 * index
        width = 420
        f.text(left, 186, label, 21, INK, 650)
        limit = 500 if index == 0 else 25 * math.ceil(max(v["seconds"] for v in all_points) / 1500)

        def x(value):
            return left + width * value / limit

        for j in range(bottom, top + 1):
            ypos = y(j / 5)
            f.line(left, ypos, left + width, ypos)
            f.text(left - 12, ypos + 6, f"{j/5:.1f}", 17, GRAY, 400, "end")
        for i in range(6):
            value = i * limit // 5
            f.text(x(value), 566, str(value), 17, GRAY, 400, "middle")
        for i, row in enumerate(series):
            points = [
                (x(v["tokens"] / 1e6 if index == 0 else v["seconds"] / 60), y(v["mean"]))
                for v in row["val"]
            ]
            for a, b in zip(points, points[1:]):
                f.line(*a, *b, palette[i], 3)
            for point in points:
                f.dot(*point, palette[i], 5)
    f.line(42, 596, 1036, 596)
    f.text(
        42,
        629,
        "Training includes compilation and optimizer steps. It excludes evaluation, checkpoint writes and pauses.",
        18,
    )
    f.save(out / "routing.svg")


def routing_map(data, out):
    """Mean normalized source weights for the five-block pilot."""
    weights = data.get("routing_weights")
    if not weights:
        return
    f = Figure(
        826,
        "Where each layer gets its input",
        "Each column gives the mean weight in percent, measured on 16,384 training positions in model D.",
    )

    def cell(x, y, weight):
        if not 0 <= weight <= 1.00001:
            raise ValueError("routing weight outside unit interval")
        m = min(1, weight**0.65)
        rgb = [round(a + (b - a) * m) for a, b in zip((235, 242, 242), (18, 64, 112), strict=True)]
        color = "#%02x%02x%02x" % tuple(rgb)
        f.out.append(f'<rect x="{x}" y="{y}" width="40" height="32" rx="3" fill="{color}"/>')
        f.text(x + 20, y + 22, str(round(weight * 100)), 16, INK if m < 0.58 else "#ffffff", 550, "middle")

    for k, y, title in (("a", 120, "Attention input"), ("m", 407, "Feed-forward input")):
        f.text(42, y + 12, title, 22, INK, 650)
        for j in range(6):
            f.text(42, y + 73 + 35 * j, "Embedding" if j == 0 else f"Block {j}", 17, INK)
        for layer in range(20):
            x = 152 + 43 * layer + 6 * (layer // 4)
            f.text(x + 20, y + 40, layer + 1, 16, GRAY, 550, "middle")
            v = weights[f"layers.{layer}.attn_res_{k}"]["mean"]
            expected = (layer + (1 if k == "m" else 0) + 3) // 4 + 1
            if len(v) != expected or not math.isclose(sum(v), 1, abs_tol=1e-5):
                raise ValueError("inconsistent routing sources")
            for j, w in enumerate(v):
                cell(x, y + 51 + 35 * j, w)
    f.line(42, 688, 1034, 688)
    f.text(42, 725, "Final readout", 20, INK, 650)
    for j, w in enumerate(weights["final_attn_res"]["mean"]):
        x = 202 + j * 140
        f.text(x, 724, "Embedding" if j == 0 else f"Block {j}", 16, INK)
        cell(x + 89, 702, w)
    f.text(
        42,
        775,
        "Blocks span four layers each. The current block contributes the sum available so far. Blank cells are unavailable.",
        17,
    )
    f.text(
        42,
        801,
        "Columns are rounded independently. Greater weight does not establish greater causal importance.",
        17,
    )
    f.save(out / "routing_weights.svg")


def pair_penalty(data, out):
    rows = [
        r
        for r in data.get("pair_exposure", [])
        if r["model"] == "e01-bigram-73m-500m" and r["contrast"] == "lookup disabled minus enabled"
    ]
    if not rows:
        return
    groups = ("no_history", "unseen", "1_to_9", "10_to_99", "100_to_999", "1000_plus")
    labels = ("No prior token", "Zero", "1–9", "10–99", "100–999", "1,000+")
    names = ("WikiText", "FineWeb-Edu", "FineMath", "Stack V2 Edu")
    domains = ("wikitext", "fineweb_edu", "finemath", "stackv2_edu")
    if len(rows) != len(groups) * len(domains):
        raise ValueError("incomplete pair lookup result")
    values = {(r["group"], r["domain"]): r for r in rows}
    f = Figure(
        704,
        "Removing the lookup hurt most after common pairs",
        "Increase in held-out loss, in nats per label, after disabling the learned pair feature in the final E model.",
    )
    for i, s in enumerate(names):
        x = 50 + 245 * i
        f.dot(x, 129, COLORS[i], 7)
        f.text(x + 17, 136, s, 20, COLORS[i], 650)
    step = 0.02
    top = max(1, math.ceil(max(r["high"] for r in rows) / step))
    bottom = min(0, math.floor(min(r["low"] for r in rows) / step))

    def y(value):
        return 535 - 350 * (value / step - bottom) / (top - bottom)

    for j in range(bottom, top + 1):
        pos = y(j * step)
        f.line(107, pos, 1035, pos, GRAY if j == 0 else LINE, 2 if j == 0 else 1)
        f.text(89, pos + 6, f"{j*step:.2f}", 17, GRAY, 400, "end")
    for i, key in enumerate(groups):
        mid = 187 + i * 153
        count = 0
        for j, domain in enumerate(domains):
            d = values[(key, domain)]
            count += d["labels"]
            x = mid + (j - 1.5) * 22
            yl, yh = y(d["low"]), y(d["high"])
            f.line(x, yl, x, yh, COLORS[j], 2)
            for h in (yl, yh):
                f.line(x - 5, h, x + 5, h, COLORS[j], 2)
            f.dot(x, y(d["delta"]), COLORS[j], 6)
        f.text(mid, 568, labels[i], 17, INK, 650, "middle")
        f.text(mid, 593, f"{count:,}", 16, GRAY, 400, "middle")
    f.line(42, 618, 1036, 618)
    f.text(
        42,
        650,
        "Bold labels give the number of times the pair appeared in training. Counts below are scored positions.",
        18,
    )
    f.text(
        42,
        678,
        "Whiskers show 95% paired intervals from resampling 8,192-token passages within each domain.",
        18,
    )
    f.save(out / "pair_penalty.svg")


def order_curves(data, out):
    """Align mixture shares and loss measurements on the same training cursor."""
    keys = ("a01-si1-73m-500m", "f01-shuffled-73m-500m")
    selected = {r["name"]: r for r in data["experiments"] if r["complete"]}
    if not data.get("order_sources") or not all(k in selected for k in keys):
        return
    runs = [selected[k] for k in keys]
    f = Figure(
        900,
        "When the reading order changes",
        "Exactly the same document fragments in two orders. Only A switches its mixture at 350M tokens.",
    )
    left, right = 250_000_000, 500_000_000
    boundary = 350_000_000

    def x(v):
        return 113 + 903 * (v - left) / (right - left)

    colors = (COLORS[0], COLORS[5])
    for i, label in enumerate(("A   Original order", "F   Shuffled documents")):
        pos = 46 + 275 * i
        f.line(pos, 124, pos + 35, 124, colors[i], 4)
        f.text(pos + 47, 130, label, 19, colors[i], 650)
    f.text(1034, 130, "Final 250M positions", 18, GRAY, 400, "end")
    code = ("code_reasoning", "nemotron_code")
    share = []
    for order in ("original", "shuffled"):
        intervals = {}
        for row in data["order_sources"]:
            if row["order"] == order and row["source"] in code and row["end"] > left:
                key = (max(left, row["start"]), row["end"])
                intervals[key] = intervals.get(key, 0.0) + row["fraction"] * 100
        share.append([(p, h) for (a, b), h in sorted(intervals.items()) for p in (a, b)])
    train = [[(p, y) for p, y, *_ in r["train"] if p >= left] for r in runs]
    held = [[(v["tokens"], v["mean"]) for v in r["val"] if v["tokens"] >= left] for r in runs]
    for i, (title, series, step) in enumerate(
        (
            ("OpenCodeReasoning and Nemotron Code   ·   share of input positions", share, 25),
            ("Training loss   ·   trailing mean over 100 updates", train, 0.2),
            ("Validation loss   ·   mean across the same four domains", held, 0.05),
        )
    ):
        bottom = 345 + i * 210
        f.text(44, bottom - 166, title, 20, INK, 650)
        values = [v for points in series for _, v in points]
        low = math.floor(min(values) / step) * step
        high = math.ceil(max(values) / step) * step
        if high == low:
            high += step

        def y(v):
            return bottom - 135 * (v - low) / (high - low)

        for j in range(round((high - low) / step) + 1):
            val = low + step * j
            f.line(x(left), y(val), x(right), y(val))
            f.text(91, y(val) + 6, f"{val:.0f}%" if i == 0 else f"{val:.2f}", 16, GRAY, 400, "end")
        f.line(x(boundary), y(low), x(boundary), y(high), GRAY, 2, "5 5")
        for color, points in zip(colors, series, strict=True):
            positions = [(x(p), y(v)) for p, v in points]
            for first, second in zip(positions, positions[1:]):
                f.line(*first, *second, color, 3)
            if i == 2:
                for point in positions:
                    f.dot(*point, color)
    for j in range(6):
        p = left + j * 50_000_000
        f.text(x(p), 802, f"{p/1e6:.0f}M", 17, INK, 650 if p == boundary else 400, "middle")
    f.line(42, 822, 1036, 822)
    f.text(
        42,
        852,
        "The upper panel groups tokens between validation checkpoints, split at the phase boundary.",
        17,
    )
    f.text(
        42,
        878,
        "Loss is in nats per valid label. The training curve samples every 25 updates and the final step.",
        17,
    )
    f.save(out / "order.svg")


def cache_speed(data, out):
    rows = [
        r
        for r in data["pooled_decode"]
        if set(r["seeds"].split()) == {"13841", "38345"}
        and r["steps"] == 16
        and r["rounds"] == 9
        and r["warmup"] == 16
    ]
    shapes = [(16, 512), (128, 512), (512, 512), (1024, 512), (128, 2048), (256, 2048)]
    if [(r["batch"], r["capacity"]) for r in rows] != shapes:
        return
    f = Figure(
        655,
        "A smaller KV cache pays off at larger batches",
        "One RTX 4090, 73M weights in BF16. Two input samples per setting and 18 timed blocks per method.",
    )
    f.text(42, 141, "Batch", 17, INK, 650)
    f.text(191, 141, "Slots", 17, INK, 650, "end")
    f.text(228, 141, "Decode throughput in tokens/s", 17, INK, 650)
    f.text(803, 141, "BF16", 17, COLORS[0], 650, "end")
    f.text(912, 141, "FP8", 17, COLORS[2], 650, "end")
    f.text(1035, 141, "Change", 17, INK, 650, "end")

    def x(t):
        return 229 + 448 * t / 120000

    for t in (0, 40000, 80000, 120000):
        f.line(x(t), 162, x(t), 560, LINE)
        f.text(x(t), 585, f"{t//1000}k" if t else "0", 16, GRAY, 400, "middle")
    for i, r in enumerate(rows):
        y = 187 + i * 63 + (28 if i >= 4 else 0)
        f.text(42, y + 7, f"{r['batch']:,}", 20, INK, 600)
        f.text(191, y + 7, f"{r['capacity']:,}", 20, INK, 500, "end")
        for key, dy, color, col in [("bf16", -8, COLORS[0], 803), ("fp8", 8, COLORS[2], 912)]:
            rate = r[key + "_tps"]
            f.line(x(0), y + dy, x(rate), y + dy, color, 12)
            f.text(col, y + 7, f"{rate:,.0f}", 19, color, 600, "end")
        delta = r["speedup"] * 100
        f.text(1035, y + 7, f"{delta:+.1f}%".replace("-", "−"), 20, INK, 650, "end")
    f.line(42, 422, 1035, 422, LINE)
    f.line(42, 603, 1035, 603)
    f.text(
        42,
        633,
        "Both methods use the same attention code. Timings include cache writes and token selection, excluding prefill.",
    )
    f.save(out / "cache.svg")


def rates(data, out):
    if not data.get("rate_pilots"):
        return
    settings = [(0.0006, 0.0006), (0.0012, 0.0006), (0.0006, 0.0024), (0.0012, 0.0024)]
    labels = ("Original rates", "AdamW × 2", "Muon × 4", "Both increases")
    lookup = {(r["adamw"], r["muon"]): r for r in data["rate_pilots"]}
    cells = [lookup[s] for s in settings]
    scores = []
    norms = []
    for row in cells:
        scores.append([(i, row[f"mean_{i}"] - cells[0][f"mean_{i}"]) for i in (250, 500, 750, 954)])
        series = [b for b in data["rate_gradients"] if b["name"] == row["name"]]
        if [b["last"] for b in series] != [*range(25, 951, 25), 954]:
            raise ValueError("missing gradient blocks")
        norms.append([((b["first"] + b["last"]) / 2, math.log2(b["norm_median"])) for b in series])
    f = Figure(
        621,
        "What changed when we raised each learning rate?",
        "Four runs on the same 125M tokens. Each optimizer starts from a peak rate of 0.0006.",
    )
    for i, label in enumerate(labels):
        x = 48 + i * 245
        f.line(x, 135, x + 34, 135, COLORS[i], 4)
        f.text(x + 46, 142, label, 19, INK, 600)
    for left, groups, title, unit in (
        (94, scores, "Validation loss change vs. original", "nats"),
        (618, norms, "Gradient norm before clipping", "log"),
    ):
        f.text(left, 200, title, 20, INK, 650)
        top, height, width = 240, 258, 405
        values = [v for group in groups for _, v in group]
        stride = 1 if unit == "log" else max(0.05, math.ceil((max(values) - min(values)) / 0.3) * 0.05)
        lo = min(math.floor(min(values) / stride), -1)
        hi = max(math.ceil(max(values) / stride), 0)
        start = 0 if unit == "log" else 250

        def xx(step):
            return left + width * (step - start) / (954 - start)

        def yy(value):
            return top + height * (hi - value / stride) / (hi - lo)

        for k in range(lo, hi + 1):
            y = yy(k * stride)
            f.line(
                left, y, left + width, y, LINE if k else GRAY, 1.6 if not k else 1, "5 4" if not k else ""
            )
            tick = f"{2**k:g}" if unit == "log" else f"{k*stride:.2f}".replace("-", "−")
            f.text(left - 13, y + 6, tick, 16, INK, 500, "end")
        for step in ([0] if not start else []) + [250, 500, 750, 954]:
            f.text(xx(step), 530, step, 16, GRAY, 500, "middle")
        for i, group in enumerate(groups):
            for (a, va), (b, vb) in zip(group, group[1:]):
                f.line(xx(a), yy(va), xx(b), yy(vb), COLORS[i], 3)
            if unit == "nats":
                for step, value in group:
                    f.dot(xx(step), yy(value), COLORS[i], 5.5)
        f.text(left + width / 2, 559, "Optimizer update", 17, INK, 600, "middle")
    f.text(
        42,
        596,
        "Loss changes are in nats. Gradient norms show medians in 25-step groups on a log scale. Clipping starts at 1.",
    )
    f.save(out / "rates.svg")


def compact_curve(rows, out):
    if not rows:
        return
    f = Figure(
        586,
        "How long did we need all 512 rows?",
        "Mean occupied rows in each 16-token interval of a batch. The model could produce up to 320 tokens.",
    )

    def x(i):
        return 108 + i * 46

    def y(v):
        return 476 - v * (292 / 512)

    for i, (label, c) in enumerate(
        (("Answer still running", COLORS[0]), ("Shrinking batch", COLORS[2]), ("Original batch", COLORS[1]))
    ):
        p = [94, 425, 732][i]
        f.line(p, 132, p + 34, 132, c, 10)
        f.text(p + 45, 138, label, 18, INK, 600)
    for level in (0, 128, 256, 384, 512):
        f.line(85, y(level), 1007, y(level))
        f.text(72, y(level) + 5, level, 16, GRAY, 400, "end")
    for i, r in enumerate(rows):
        f.line(x(i), y(0), x(i), y(r["active"]), COLORS[0], 34)
    for key, c in (("fixed", COLORS[1]), ("shrink", COLORS[2])):
        for i, r in enumerate(rows):
            f.line(x(i) - 23, y(r[key]), x(i) + 23, y(r[key]), c, 3)
            if i:
                f.line(x(i) - 23, y(rows[i - 1][key]), x(i) - 23, y(r[key]), c, 3)
    for i in range(0, 21, 4):
        f.text(x(i) - 23, 502, 16 * i, 16, GRAY, 400, "middle")
    f.text(544, 533, "Generated tokens per row", 18, INK, 600, "middle")
    f.text(
        42,
        568,
        "The decoder can switch to 256, 128, 64 or 32 rows every 16 steps. Remaining rows move with their caches.",
        16,
    )
    f.save(out / "compact.svg")


def rate_confirmation(data, out):
    arms = data.get("confirmed")
    if not arms:
        return
    stats = {(r["effect"], r["domain"]): r for r in data["confirmation_effects"]}
    f = Figure(
        562,
        "Do the two changes add up?",
        "All four runs used the same 500M positions. Each estimate compares the same held-out items.",
    )
    keys = (
        ("ordinary_rate", "Raise rates, ordinary"),
        ("five_block_rate", "Raise rates, five blocks"),
        ("original_residual", "Add blocks, original rates"),
        ("selected_residual", "Add blocks, higher rates"),
        ("interaction", "Difference in changes"),
    )
    f.text(42, 139, "Comparison", 20, INK, 650)
    for i, (_, label) in enumerate(keys):
        f.text(42, 211 + 63 * i, label, 18, INK, 650 if i == 4 else 400)
    f.line(42, 425, 1038, 425, width=1.3)
    for j, (domain, title, unit, scale, places, color) in enumerate(
        (
            ("mean", "Text loss · nats", "← lower loss", 1, 3, COLORS[0]),
            ("science", "Science · points", "higher accuracy →", 100, 2, COLORS[2]),
        )
    ):
        x0 = 296 + j * 389
        span = 260
        values = [stats[key, domain] for key, _ in keys]
        low = min(0, *[r["low"] * scale for r in values])
        high = max(0, *[r["high"] * scale for r in values])
        tick = max(10**-places, 10 ** math.floor(math.log10(max(1e-8, (high - low) / 2))))
        if (high - low) / tick > 7:
            tick *= 2
        if (high - low) / tick > 7:
            tick *= 2.5
        left = min(-1, math.floor(low / tick))
        right = max(1, math.ceil(high / tick))

        def x(v):
            return x0 + span * (v / tick - left) / (right - left)

        f.text(x0, 139, title, 20, INK, 650)
        f.text(x0, 165, unit, 16, color, 500)
        for idx in range(left, right + 1):
            if (right - left) > 5 and idx % 2:
                continue
            pos = x(idx * tick)
            f.line(pos, 181, pos, 475, GRAY if idx == 0 else LINE, 1.6 if idx == 0 else 1)
            f.text(pos, 500, format(idx * tick, ".3g"), 15, GRAY, 400, "middle")
        for i, value in enumerate(values):
            low_bound, center, high_bound = (scale * value[k] for k in ("low", "delta", "high"))
            y = 205 + 63 * i
            c = color if i < 4 else COLORS[3]
            f.line(x(low_bound), y, x(high_bound), y, c, 3)
            f.line(x(low_bound), y - 5, x(low_bound), y + 5, c, 2)
            f.line(x(high_bound), y - 5, x(high_bound), y + 5, c, 2)
            f.dot(x(center), y, c, 6.5)
            f.text(x0 + 351, y + 6, f"{center:+.{places}f}", 18, c, 600, "end")
    f.text(
        42,
        542,
        "Lines show paired 95% intervals for one seed. The tuned five-block run also changed how we compute the layers.",
        16,
    )
    f.save(out / "confirmation.svg")


def horizon_figure(data, out):
    effects = data.get("prefix_effects", [])
    if not effects:
        return
    records = data["prefix_rates"]
    first, last, stable = (effects[0][k] for k in ("first", "last", "stable_end"))
    final = next(v["tokens"] for v in records if v["step"] == last)
    figure = Figure(
        565,
        "What if we had stopped at 524 million tokens?",
        f"Same weights and optimizers at step {first-1:,}. Both replays finish at {final:,} positions.",
    )
    figure.text(42, 142, "Rate as a share of the peak", 20, INK, 650)
    figure.text(526, 142, "Loss change after early cooldown", 20, INK, 650)
    figure.text(526, 172, "Nats per label, with paired 95% intervals", 17)
    for x0, label, color in ((42, "Original", COLORS[0]), (208, "Early cooldown", COLORS[1])):
        figure.line(x0, 167, x0 + 27, 167, color, 4)
        figure.text(x0 + 36, 173, label, 17, color, 600)

    def x(step):
        return 103 + 341 * (step - first + 1) / (last - first + 1)

    def y(rate):
        return 444 - rate * 218

    for rate in (0, 0.25, 0.5, 0.75, 1):
        figure.line(103, y(rate), 444, y(rate))
        figure.text(90, y(rate) + 5, f"{rate:.0%}", 16, anchor="end")
    for step in (first - 1, stable, last):
        figure.line(x(step), 210, x(step), 444, LINE, 1, "4 3")
        figure.text(x(step), 472, f"{step:,}", 16, anchor="middle")
    figure.text(272, 502, "Update", 17, INK, 550, "middle")
    for role, color in (("control", COLORS[0]), ("candidate", COLORS[1])):
        rows = [v for v in records if v["role"] == role]
        peak = max(v["lr"] for v in rows)
        points = " ".join(f'{x(v["step"]):.2f},{y(v["lr"]/peak):.2f}' for v in rows)
        figure.out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        figure.dot(x(last), y(rows[-1]["lr"] / peak), color)
    figure.line(486, 126, 486, 506)
    low = min(-1, math.floor(min(e["low"] for e in effects) * 100)) / 100
    high = max(0, math.ceil(max(e["high"] for e in effects) * 100)) / 100

    def axis(v):
        return 688 + 251 * (v - low) / (high - low)

    for tick in sorted(set([low, 0, high])):
        figure.line(axis(tick), 209, axis(tick), 445, GRAY if tick == 0 else LINE, 1)
        figure.text(axis(tick), 472, f"{tick:.2f}", 16, anchor="middle")
    names = dict(
        mean="Mean",
        wikitext="WikiText",
        fineweb_edu="FineWeb-Edu",
        finemath="FineMath",
        stackv2_edu="Stack V2 Edu",
    )
    for i, e in enumerate(effects):
        center = 232 + i * 48
        color = INK if e["domain"] == "mean" else COLORS[1]
        figure.text(526, center + 6, names[e["domain"]], 18, color, 650 if not i else 500)
        figure.line(axis(e["low"]), center, axis(e["high"]), center, color, 3)
        figure.dot(axis(e["delta"]), center, color, 6)
        figure.text(1036, center + 6, f'{e["delta"]:+.4f}', 17, color, 600, "end")
    figure.text(805, 502, "Lower loss to the left of zero", 17, INK, 550, "middle")
    figure.text(
        42,
        542,
        "The original run continued to 2.5B positions. Neither replay contributed weights to a candidate.",
        17,
    )
    figure.save(out / "cooldown.svg")


def visit_chart(data, out):
    rows = data.get("visits", [])
    if len(rows) != 4:
        return
    f = Figure(
        575,
        "Which of the 131,072 attempts helped train the model?",
        "Each update samples 512 answers. Only groups with both right and wrong answers contribute.",
    )
    for pos, title, detail in [
        (42, "Attempts per visit", "× passes over the data"),
        (287, "Attempts used", "Share of all answers"),
        (608, "Questions used", "Distinct prompts"),
        (844, "Solved on dev", "GSM8K     OpenMath"),
    ]:
        f.text(pos, 143, title, 19, INK, 650)
        f.text(pos, 170, detail, 16)
    for i, r in enumerate(rows):
        y = 219 + i * 57 + (44 if i == 3 else 0)
        color = COLORS[0] if i < 3 else COLORS[2]
        f.text(
            42, y + 6, f"{r['draws']} × {r['passes']}    ·    {r['questions']:,} questions", 17, INK, 550
        )
        f.line(287, y, 498, y, LINE, 13)
        f.line(287, y, 287 + r["share_contributing"] * 211, y, color, 13)
        f.text(572, y + 6, f"{r['share_contributing']:.1%}", 19, color, 650, "end")
        f.text(693, y + 6, f"{r['ever_mixed']:,}", 20, INK, 550, "end")
        f.text(889, y + 6, round(512 * r["gsm"]), 19, INK, 550, "end")
        f.text(1004, y + 6, round(1024 * r["proxy"]), 19, INK, 550, "end")
    f.line(42, 379, 1035, 379)
    f.line(42, 479, 1035, 479)
    f.text(42, 511, "The first three runs use the same 16,384 questions. The fourth adds 16,384 more.", 18)
    f.text(
        42,
        542,
        "Each visit samples fresh answers. We count correct answers out of 512 on GSM8K and 1,024 on OpenMath.",
        17,
    )
    f.save(out / "visits.svg")


def budget_chart(data, out):
    """Show comparable optimization time and the two question sets on shared accuracy scales."""
    rows = data.get("practice_budget", [])
    if not rows:
        return
    names = ("h-math-common", "h-math-repeats", "h-tiny-plain")
    if tuple(r["name"] for r in rows) != names:
        raise ValueError("unexpected budget arms")
    f = Figure(
        514,
        "What could we do with six minutes of math training?",
        "Each run started from the same model trained on 2.5B tokens. Scores are on development questions.",
    )
    styles = (("Shared examples", GRAY), ("Repeat examples", COLORS[0]), ("Add TinyGSM", COLORS[2]))
    fields = (
        (285, "Training time", "seconds", 1),
        (558, "GSM8K", "gsm", 512),
        (823, "OpenMath", "proxy", 1024),
    )
    ceiling = max(0.30, math.ceil(max(r[k] for r in rows for k in ("gsm", "proxy")) * 10) / 10)
    seconds = math.ceil(max(r["seconds"] for r in rows) / 100) * 100
    for x, title, k, count in fields:
        f.text(x, 142, title, 21, INK, 650)
        f.text(x, 169, "Seconds in updates" if k == "seconds" else f"Right out of {count:,}", 17, GRAY)
        limit = seconds if k == "seconds" else ceiling
        for i, (r, (label, color)) in enumerate(zip(rows, styles, strict=True)):
            y = 218 + i * 63 + (16 if i else 0)
            if k == "seconds":
                f.text(42, y + 7, label, 20, color, 650)
            value = r[k]
            if not 0 <= value <= limit:
                raise ValueError("invalid question score or time")
            f.line(x, y, x + 153, y, LINE, 12)
            f.line(x, y, x + 153 * value / limit, y, color, 12)
            f.text(x + 209, y + 6, round(value * count), 19, color, 650, "end")
    f.line(42, 252, 1038, 252)
    f.line(42, 403, 1038, 403)
    f.text(
        42,
        444,
        f"The last two lessons used {rows[1]['inputs']/1e6:.2f}M and {rows[2]['inputs']/1e6:.2f}M input tokens. "
        f"They had {rows[1]['labels']/1e6:.2f}M and {rows[2]['labels']/1e6:.2f}M targets.",
        18,
    )
    f.text(
        42,
        478,
        f"Time bars run from zero to {seconds} seconds. Both accuracy scales run from zero to {ceiling:.0%}.",
        18,
    )
    f.save(out / "budget.svg")


def penalty_chart(data, out):
    """Compare the four penalties at fixed exposure to the same arithmetic lesson."""
    rows = sorted(
        (r for r in data.get("arithmetic_retention", []) if r["size"] == "expanded"),
        key=lambda r: r["kl"],
    )
    if len(rows) < 4:
        return
    if [r["kl"] for r in rows] != [0, 0.005, 0.05, 0.5]:
        raise ValueError("unexpected arithmetic penalty")
    ref = {r["name"]: r["metrics"] for r in data["evaluations"]}
    source = rows[0]["parent"]
    first = {
        "text_change": 0,
        "science": ref[source + "-dev"]["science/score"],
        "gsm": ref[source + "-math-dev"]["gsm8k-dev/pass1"],
        "proxy": ref[source + "-math-proxy"]["openmath-proxy/pass1"],
    }
    if any(
        r["parent"] != source or not math.isclose(r["science"] - r["science_change"], first["science"])
        for r in rows
    ):
        raise ValueError("inconsistent starting scores")
    f = Figure(
        580,
        "How much reading ability can we keep?",
        f"Each copy saw the same {rows[0]['examples']:,} math examples. A higher penalty favors the original text predictions.",
    )
    entries = [first, *rows]
    tones = (GRAY, COLORS[1], COLORS[0], COLORS[0], COLORS[0])
    f.text(42, 146, "Penalty", 21, INK, 650)
    f.text(42, 174, "KL weight", 17)
    axes = (
        (213, "Perplexity", "Ratio to start", "text_change"),
        (432, "Science", "Mean score", "science"),
        (649, "GSM8K", "Right of 512", "gsm"),
        (866, "OpenMath", "Right of 1,024", "proxy"),
    )
    for x, title, subtitle, key in axes:
        f.text(x, 146, title, 21, INK, 650)
        f.text(x, 174, subtitle, 17)
        points = [r[key] for r in entries]
        if key == "text_change":
            points = [math.exp(v) for v in points]
            labels = [f"{v:.3f}×" for v in points]
        elif key == "science":
            labels = [f"{v:.1%}" for v in points]
        else:
            labels = [f"{v * (512 if key == 'gsm' else 1024):.0f}" for v in points]
        if not all(v >= 0 and math.isfinite(v) for v in points) or not max(points):
            raise ValueError("invalid arithmetic scores")
        limit = max(points) * 1.04
        for i, (v, label, color) in enumerate(zip(points, labels, tones, strict=True)):
            y = 219 + 54 * i + 14 * bool(i)
            if key == "text_change":
                left = "Before practice" if not i else "None" if i == 1 else str(rows[i - 1]["kl"])
                f.text(42, y + 6, left, 19, color, 650)
            f.line(x, y, x + 100, y, LINE, 8)
            f.line(x, y, x + 100 * v / limit, y, color, 8)
            f.text(x + 172, y + 6, label, 18, color, 650, "end")
    for y in (253, 484):
        f.line(42, y, 1038, y, LINE)
    f.text(
        42,
        523,
        "Each column starts at zero. Lower perplexity is better. All three task scores use development questions.",
        18,
    )
    f.text(
        42,
        555,
        "The first row shows H01 before this lesson. Perplexity is the geometric mean across four text sources.",
        18,
    )
    f.save(out / "penalties.svg")


def lesson_chart(data, out):
    """Compare the same two stages in opposite orders with a shorter second-stage control."""
    rows = data.get("lessons", [])
    if not rows:
        return
    if len(rows) != 5:
        raise ValueError("incomplete lesson order")
    practice, full, full_last, short_last, practice_last = rows
    if [r["name"] for r in rows[1:]] != [
        "h-full-first",
        "h-full-last",
        "h-short-last",
        "h-practice-last",
    ] or (
        practice["parent"] != full["parent"]
        or full_last["parent"] != short_last["parent"]
        or full_last["parent"] != practice["name"]
        or practice_last["parent"] != full["name"]
    ):
        raise ValueError("inconsistent lesson order")
    paths = (
        ("Arithmetic", "Full solutions", practice, full_last),
        ("Full solutions", "Arithmetic", full, practice_last),
        ("Arithmetic", "Short solutions", practice, short_last),
    )
    limit = max(
        10, max(math.ceil(abs(b[k] - a[k]) * 10) * 10 for _, _, a, b in paths for k in ("gsm", "proxy"))
    )
    f = Figure(
        515,
        "What changed after the second lesson?",
        "Counts show correct development answers after the first and second lessons. Bars show the net change.",
    )
    f.text(40, 140, "Lesson order", 20, INK, 650)
    f.text(40, 170, "First  →  second", 16)
    for i, (start, finish, a, b) in enumerate(paths):
        y = 220 + 76 * i
        if i == 1:
            f.out.append(f'<rect x="25" y="{y-35}" width="1028" height="70" fill="#EDF2EE"/>')
        f.text(40, y - 2, f"{start} → {finish}", 17, INK, 650)
        f.text(40, y + 22, f"{(a['seconds']+b['seconds'])/60:.1f} min in both stages", 16)
    for left, k, title, n in ((311, "gsm", "GSM8K", 512), (691, "proxy", "OpenMath", 1024)):
        f.text(left, 140, f"{title}   ·   {n:,} questions", 20, INK, 650)
        f.text(left, 170, "Answers", 16)
        x0 = left + 208
        for j, label in enumerate(("Fewer", "0", "More")):
            pos = x0 + 79 * (j - 1)
            f.text(pos, 170, label, 15, GRAY, 550, "middle")
            f.line(pos, 184, pos, 404, GRAY if j == 1 else LINE)
        for i, (_, _, a, b) in enumerate(paths):
            y = 220 + 76 * i
            counts = [round(r[k] * n) for r in (a, b)]
            if not all(0 <= v <= n for v in counts):
                raise ValueError("invalid development accuracy")
            d = counts[1] - counts[0]
            tone = COLORS[0] if d > 0 else COLORS[1] if d < 0 else GRAY
            end = x0 + 79 * d / n * 100 / limit
            f.text(left, y + 6, f"{counts[0]} → {counts[1]}", 18, INK, 580)
            f.line(x0, y, end, y, tone, 9)
            f.text(left + 343, y + 6, f"{d:+d}" if d else "0", 18, tone, 650, "end")
    f.line(40, 405, 1038, 405)
    f.text(
        40,
        441,
        "The first two rows switch the order of identical lessons. We reset the optimizer between lessons.",
        17,
    )
    f.text(
        40,
        474,
        f"Both axes run from −{limit} to +{limit} accuracy points. Times sum training steps across the two stages.",
        17,
    )
    f.save(out / "lessons.svg")


def movement_chart(data, out):
    """Show both pairs with similar relative movement on a common scale."""
    rows = data.get("fit_rates", [])
    if not rows:
        return
    by_name = {r["name"]: r for r in rows}
    names = ("b01-practice-low", "g08-practice", "b01-practice", "g08-practice-high")
    if len(rows) != 4 or set(by_name) != set(names):
        raise ValueError("expected four rate comparisons")
    colors = {"B01": COLORS[0], "G08": COLORS[2]}
    f = Figure(
        542,
        "The same math lesson moved the weights by different amounts",
        "Change relative to the initial weights after 3,594 updates on the same arithmetic problems.",
    )
    for x, label in [(42, "Model"), (120, "Peak rate"), (262, "Attention"), (487, "Feed-forward")]:
        f.text(x, 139, label, 18, INK, 650)
    for x, label, detail in [
        (792, "GSM8K", "of 512"),
        (921, "OpenMath", "of 1,024"),
        (1038, "Perplexity", "vs. start"),
    ]:
        f.text(x, 139, label, 18, INK, 650, "end")
        f.text(x, 165, detail, 16, GRAY, 400, "end")
    f.text(120, 165, "Math fit", 16)
    fields = ("attention_relative", "mlp_relative")
    limit = max(0.20, math.ceil(10 * max(r[k] for k in fields for r in rows)) / 10)
    f.out.append('<rect x="28" y="310" width="1026" height="132" fill="#ECF1ED"/>')
    for start in (232, 464):
        for j in range(3):
            x = start + 69 * j
            f.line(x, 178, x, 442)
            f.text(x, 165, f"{100*limit*j/2:.0f}%", 15, GRAY, 400, "middle")
    for i, name in enumerate(names):
        r = by_name[name]
        y = 212 + 66 * i
        label = name.split("-")[0].upper()
        c = colors[label]
        f.text(42, y + 6, label, 20, c, 650)
        f.text(120, y + 6, f"{r['lr']:.6f}".rstrip("0"), 18, INK)
        for start, k in zip((232, 464), fields, strict=True):
            val = r[k]
            f.line(start, y, start + 138 * val / limit, y, c, 14)
            f.text(start + 203, y + 6, f"{100*val:.1f}%", 18, c, 650, "end")
        for x, k, count in ((792, "gsm", 512), (921, "proxy", 1024)):
            f.text(x, y + 6, round(r[k] * count), 20, INK, 650, "end")
        f.text(1038, y + 6, f"{r['perplexity_ratio']:.2f}×", 19, INK, 500, "end")
    f.line(28, 310, 1054, 310)
    f.text(
        42,
        477,
        "The bars divide the RMS change by the RMS starting weight. Both sets of bars use the same scale.",
        17,
    )
    f.text(
        42,
        509,
        "Math columns count correct development answers. Lower text perplexity is better. Peak rates are rounded.",
        17,
    )
    f.save(out / "movement.svg")


def practice_chart(data, out):
    """Hold the training question order constant and show each starting point."""
    rows = data.get("arithmetic_ladder", [])
    if not rows:
        return
    by_source = {r["source"]: r for r in rows if r["name"] != "r-practice-low"}
    public = {
        r["name"]: r["metrics"]
        for r in data["evaluations"]
        if r["name"] in ("released-math-dev", "released-math-proxy")
    }
    labels = (
        ("bare-73m", "Random weights"),
        ("a01-si1-73m-500m", "A  ·  documents"),
        ("b01-token-73m-500m", "B  ·  token quotas"),
        ("g08-rates-73m-500m", "G08  ·  rates"),
        ("g09-routed-73m-500m", "G09  ·  routing"),
        ("k01-mix-73m-500m", "K01  ·  19 sources"),
        ("h01-mix-73m-2500m", "H01  ·  2.5B tokens"),
        ("released", "Public weights"),
    )
    if len(rows) != 9 or set(by_source) != {k for k, _ in labels}:
        raise ValueError("missing arithmetic starting point")
    reference = (
        public["released-math-dev"]["gsm8k-dev/pass1"],
        public["released-math-proxy"]["openmath-proxy/pass1"],
    )
    limit = max(40, math.ceil(10 * max(*reference, *(max(r["gsm"], r["proxy"]) for r in rows))) * 10)
    f = Figure(
        715,
        "How much did pretraining buy on word problems?",
        "Development accuracy after the same 307,389 training examples at the same peak learning rate.",
    )
    panels = ((290, "gsm", "GSM8K", 512), (703, "proxy", "OpenMath", 1024))
    for (x, key, title, n), ref in zip(panels, reference, strict=True):
        f.text(x, 137, f"{title}   ·   {n:,} questions", 20, INK, 650)
        span = 253
        for tick in range(0, limit + 1, 10):
            pos = x + span * tick / limit
            f.text(pos, 168, f"{tick}%", 16, GRAY, 400, "middle")
            f.line(pos, 180, pos, 582, LINE)
        here = x + span * ref * 100 / limit
        f.line(here, 180, here, 582, COLORS[1], 2, "6 6")
        for i, (parent, label) in enumerate(labels):
            y = 204 + 46 * i + (20 if i > 0 else 0) + (20 if i > 5 else 0)
            color = COLORS[0] if 1 <= i <= 5 else COLORS[2] if i == 6 else INK
            if key == "gsm":
                f.text(42, y + 6, label, 19, color, 650)
            value = by_source[parent][key] * 100
            if not 0 <= value <= 100:
                raise ValueError("bad development accuracy")
            end = x + span * value / limit
            f.line(x, y, end, y, color, 5)
            f.dot(end, y, color, 6)
            f.text(x + 329, y + 6, f"{value:.1f}%", 18, color, 650, "end")
    for y in (236, 486):
        f.line(42, y, 1038, y, LINE)
    f.line(42, 614, 93, 614, COLORS[1], 2, "6 6")
    f.text(107, 620, "Published checkpoint before this lesson", 18)
    f.text(
        42,
        661,
        "The five blue rows each used 500M pretraining positions. H01 kept K01’s source proportions.",
        18,
    )
    f.text(42, 689, "The public model had already received both pretraining and task training.", 18)
    f.save(out / "practice.svg")


def solution_chart(data, out):
    """Compare the same two interventions on each model, with a common axis for both tasks."""
    effects = {
        (r["parent"], r["task"], r["effect"]): r
        for r in data.get("solution_effects", [])
        if not r["clean"] and r["effect"] != "interaction"
    }
    if len(effects) != 12:
        return
    rows = []
    configs = (("released", "Published model"), ("h01-mix-73m-2500m", "Trained from scratch"))
    for j, (parent, label) in enumerate(configs):
        for i, (key, title) in enumerate(
            (("originals", "Originals"), ("rewrites", "Rewrites"), ("both", "Both together"))
        ):
            a, b = (effects[parent, task, key] for task in ("gsm8k-dev", "openmath-proxy"))
            rows.append((j, i, label, title, (a, b)))
    limit = max(abs(r[k]) * 100 for r in effects.values() for k in ("low", "high"))
    limit = max(5, math.ceil(limit / 5) * 5)
    f = Figure(
        645,
        "What changes when we shorten the worked solutions?",
        "Change in development accuracy in percentage points. Lines show paired 95% intervals.",
    )
    midpoints = (418, 830)
    for x, task in zip(
        midpoints, ("GSM8K   ·   512 questions", "OpenMath   ·   1,024 questions"), strict=True
    ):
        f.text(x, 137, task, 20, INK, 650, "middle")
        for tick in (-limit, -limit / 2, 0, limit / 2, limit):
            pos = x + 145 * tick / limit
            f.text(pos, 169, f"{tick:+g}" if tick else "0", 16, GRAY, 400, "middle")
            f.line(pos, 184, pos, 524, GRAY if tick == 0 else LINE, 1.4 if tick == 0 else 1)
    for j, i, label, title, pair in rows:
        color = COLORS[0 if j == 0 else 2]
        base = 205 + 177 * j
        if not i:
            f.text(42, base, label, 19, color, 650)
        y = base + 31 + i * 47
        f.text(60, y + 6, title, 18, INK)
        for x, r in zip(midpoints, pair, strict=True):
            lo, mid, hi = (x + 145 * 100 * r[k] / limit for k in ("low", "delta", "high"))
            f.line(lo, y, hi, y, color, 3)
            f.dot(mid, y, color, 6)
            f.text(x + 210, y + 6, f"{100 * r['delta']:+.1f}", 18, color, 650, "end")
    f.line(42, 543, 1036, 543)
    f.text(
        42, 576, "Originals and rewrites each average over the two ways to train on the other source.", 18
    )
    f.text(
        42, 608, "Both together compares shortening both sets of answers with keeping both as written.", 18
    )
    f.save(out / "solutions.svg")


def retention_chart(data, out):
    rows = data.get("science_retention", [])
    if len(rows) != 4:
        return
    f = Figure(
        532,
        "Can we teach science without losing ground on text?",
        "Each pair starts from the same weights and has the same 729 updates on 27,183 questions.",
    )
    for x, heading in (
        (42, "Science training"),
        (289, "Science gain"),
        (626, "Text loss increase"),
        (1036, "Training"),
    ):
        f.text(x, 139, heading, 19, INK, 650, "end" if x == 1036 else "start")
    f.text(289, 163, "Percentage points   ·   higher is better", 15)
    f.text(626, 163, "Nats per token   ·   lower is better", 15)
    f.text(1036, 163, "Seconds", 15, anchor="end")
    centers = [236, 280, 352, 396]
    for i, (r, y) in enumerate(zip(rows, centers, strict=True)):
        if i == 2:
            f.line(42, 316, 267, 316)
        accent = COLORS[2] if r["kl"] else COLORS[0]
        name = "Release" if r["parent"] == "released" else "H01"
        label = name + (" + retention" if r["kl"] else " + ranking only")
        f.text(42, y + 6, label, 18, accent, 600)
        f.text(1036, y + 6, f"{r['seconds']:.0f}", 18, INK, 600, "end")
    for key, left, right, minimum, digits in (("science_pp", 289, 490, 12, 2), ("text", 626, 827, 0.15, 3)):
        lo = min(0, min(r[key + "_low"] for r in rows))
        hi = max(minimum, max(r[key + "_high"] for r in rows))

        def x(v):
            return left + (v - lo) / (hi - lo) * (right - left)

        for tick in (lo, (lo + hi) / 2, hi):
            f.line(x(tick), 203, x(tick), 415)
            label = f"{tick:g}" if key == "science_pp" else f"{tick:.3f}"
            f.text(x(tick), 194, label, 15, anchor="middle")
        for y, r in zip(centers, rows, strict=True):
            v = r[key + "_delta"]
            low, high = (r[key + "_" + side] for side in ("low", "high"))
            accent = COLORS[2] if r["kl"] else COLORS[0]
            f.line(x(0), y, x(v), y, accent, 8)
            f.line(x(low), y, x(high), y, INK, 2)
            for t in (low, high):
                f.line(x(t), y - 6, x(t), y + 6, INK, 1.8)
            f.dot(x(v), y, accent, 5)
            f.text(right + 87, y + 6, f"{v:+.{digits}f}", 18, accent, 650, "end")
    f.line(42, 434, 1036, 434)
    f.text(
        42,
        462,
        "Retention adds a penalty for changing the starting model’s predictions on sampled training text.",
        17,
    )
    f.text(
        42,
        489,
        "Whiskers give paired 95% intervals on development questions and text windows. Time excludes evaluation.",
        17,
    )
    f.save(out / "retention.svg")


def intervention_chart(data, out):
    rows = data.get("interventions", [])
    if not rows:
        return
    last = 207 + len(rows) * 47
    f = Figure(
        last + 123,
        "What helped at 500 million training tokens?",
        "Higher is better in both columns. Each line compares a change against its own starting recipe.",
    )
    f.text(40, 136, "Change", 18, INK, 650)
    f.text(345, 136, "Runs", 18, INK, 650, "middle")
    f.text(553, 136, "Perplexity reduction", 18, INK, 650, "middle")
    f.text(888, 136, "Science gain in points", 18, INK, 650, "middle")
    for i, r in enumerate(rows):
        y = 207 + i * 47
        if i % 2 == 0:
            f.out.append(f'<rect x="29" y="{y-22}" width="1021" height="44" fill="#EDF2EE"/>')
        f.text(40, y + 6, r["change"], 16.5, INK, 540)
        f.text(345, y + 6, r["comparison"], 15, GRAY, 500, "middle")
    for left, right, k, field, unit in [
        (422, 616, "perplexity", "perplexity_drop_pct", "%"),
        (747, 948, "science", "science_change_pp", ""),
    ]:
        lo = min(r[k + "_low"] for r in rows)
        hi = max(r[k + "_high"] for r in rows)
        if k == "perplexity":
            a, b = min(-3, math.floor(lo)), max(12, math.ceil(hi))
        else:
            b = max(5, math.ceil(max(abs(lo), abs(hi))))
            a = -b

        def x(v):
            return left + (right - left) * (v - a) / (b - a)

        for t in (a, 0, b):
            f.text(x(t), 172, f"{t:+d}{unit}" if t else "0", 15, GRAY, anchor="middle")
            f.line(x(t), 181, x(t), last - 26, GRAY if t == 0 else LINE, 1.15 if t == 0 else 1)
        for i, r in enumerate(rows):
            y = 207 + i * 47
            val = r[field]
            lower, upper = r[k + "_low"], r[k + "_high"]
            c = COLORS[0] if lower > 0 else COLORS[1] if upper < 0 else GRAY
            f.line(x(lower), y, x(upper), y, c, 2.3)
            for xx in (x(lower), x(upper)):
                f.line(xx, y - 4, xx, y + 4, c, 1.7)
            f.dot(x(val), y, c, 5.3)
            f.text(right + 91, y + 6, f"{val:+.2f}{unit}", 17, c, 650, "end")
    f.line(40, last - 9, 1040, last - 9)
    f.text(
        40,
        last + 20,
        "Whiskers show paired 95% intervals over text windows or development questions, conditional on the trained weights.",
        16,
    )
    f.text(
        40,
        last + 49,
        "A → B and B → C average two initializations. Numbered pairs use one. The changes have different baselines.",
        16,
    )
    f.text(
        40,
        last + 78,
        "Perplexity uses the geometric mean over four domains. Science gives the three tasks equal weight.",
        16,
    )
    f.save(out / "changes.svg")


def repeat_chart(data, out):
    rows = data.get("repeat_effects", [])
    if not rows:
        return
    bottom = 199 + 57 * len(rows)
    f = Figure(
        bottom + 97,
        "Did the same change help twice?",
        "Each pair compares 500M-token runs at two initializations. Positive values favor the new recipe.",
    )
    f.text(40, 130, "Training change", 19, INK, 650)
    f.text(474, 130, "Perplexity reduction", 19, INK, 650, "middle")
    f.text(857, 130, "Science gain in points", 19, INK, 650, "middle")
    for i, r in enumerate(rows):
        y = 199 + i * 57
        if i % 2 == 0:
            f.out.append(f'<rect x="29" y="{y-27}" width="1021" height="54" fill="#EDF2EE"/>')
        f.text(40, y + 6, r["change"], 16.5, INK, 550)

    def mark(x, y, i):
        if i == 0:
            f.dot(x, y, COLORS[0], 5)
        else:
            f.out.append(f'<polygon points="{x},{y-6} {x+6},{y} {x},{y+6} {x-6},{y}" fill="{COLORS[1]}"/>')

    for x0, x1, key, unit in [(300, 475, "ppl_drop_pct", "%"), (690, 865, "science_pp", "")]:
        fields = ("first_" + key, "second_" + key)
        values = [r[k] for r in rows for k in fields]
        lo, hi = min(-2, math.floor(min(values))), max(2, math.ceil(max(values)))
        if not unit:
            hi = max(hi, -lo)
            lo = -hi

        def scale(v):
            return x0 + (v - lo) * (x1 - x0) / (hi - lo)

        for t in (lo, 0, hi):
            f.text(scale(t), 161, f"{t:+d}{unit}" if t else "0", 15, GRAY, anchor="middle")
            f.line(scale(t), 173, scale(t), bottom - 31, GRAY if t == 0 else LINE, 1.25)
        for j, seed in enumerate((1337, 7331)):
            x = x1 + 89 + 83 * j
            mark(x - 55, 156, j)
            f.text(x, 161, str(seed), 16, COLORS[j], 620, "end")
        for i, r in enumerate(rows):
            y = 199 + i * 57
            a, b = [scale(r[k]) for k in fields]
            f.line(a, y - 7, b, y + 7, GRAY, 1.5)
            for j, key2 in enumerate(fields):
                val = r[key2]
                mark(scale(val), y - 7 + j * 14, j)
                f.text(x1 + 89 + 83 * j, y + 6, f"{val:+.2f}{unit}", 17, COLORS[j], 630, "end")

    f.line(40, bottom - 15, 1040, bottom - 15)
    f.text(
        40,
        bottom + 16,
        "Blue circles show seed 1337. Orange diamonds show seed 7331. We kept the data order fixed between seeds.",
        16,
    )
    f.text(
        40,
        bottom + 47,
        "Perplexity is a geometric mean over four sources. Science averages three development accuracies.",
        16,
    )
    f.save(out / "repeat.svg")


def continuation_chart(data, out):
    rows = data.get("continuation_loss", [])
    if not rows:
        return
    f = Figure(
        568,
        "Fresh documents were harder to predict during training",
        "Loss for the fresh run minus loss for the repeat run, in nats per valid label. Below zero favors fresh data.",
    )
    f.text(41, 137, "Each pair ends at one validation", 19, INK, 600)
    for x0, label, color in [(482, "Training interval", COLORS[1]), (760, "Held-out text", COLORS[0])]:
        f.line(x0, 131, x0 + 32, 131, color, 10)
        f.text(x0 + 44, 137, label, 18, color, 600)
    bound = max(abs(d[k]) for d in rows for k in ("train_gap", "val_gap"))
    step = max(0.001, math.ceil(bound * 250) / 1000)
    low = min(-1, math.floor(min(d[k] for d in rows for k in ("train_gap", "val_gap")) / step))

    def y(v):
        return 180 + (4 - v / step) * 243 / (4 - low)

    for i in range(low, 5):
        v = i * step
        f.line(138, y(v), 1029, y(v), GRAY if i == 0 else LINE, 1.7 if i == 0 else 1)
        f.text(123, y(v) + 6, f"{v:+.3f}" if i else "0", 17, INK if i == 0 else GRAY, anchor="end")
    for i, r in enumerate(rows):
        center = 138 + 891 * (i + 0.5) / len(rows)
        for shift, key, color in [(-10, "train_gap", COLORS[1]), (10, "val_gap", COLORS[0])]:
            x = center + shift
            v = y(r[key])
            f.line(x, y(0), x, v, color, 13)
            f.dot(x, v, color, 3)
        f.text(center, 462, f"{r['tokens']/1e6:.1f}M", 16, INK, 500, "middle")
    f.text(580, 492, "Additional training positions", 17, anchor="middle")
    f.line(41, 511, 1037, 511)
    f.text(
        41,
        544,
        "Each training interval covers 500 updates except the last, which covers 315. Both models began at 2.5B positions.",
        16,
    )
    f.save(out / "continuation.svg")


def trajectory(data, out):
    rows = data.get("milestones", [])[:5]
    if not rows:
        return
    effects = data["transitions"][:4]
    if len(rows) != 5 or len(effects) != 4:
        raise ValueError("missing checkpoint")
    f = Figure(
        642,
        "When did the science answers change?",
        "One run from scratch. Scores give each task equal weight. Counts below give each question equal weight.",
    )
    f.text(41, 140, "Science development accuracy", 20, INK, 650)
    score = [100 * v["science"] for v in rows]
    low = math.floor(min(score)) - 1
    high = math.ceil(max(score)) + 1

    def x(i):
        return 143 + i * 208

    def y(v):
        return 326 - 147 * (v - low) / (high - low)

    for v in [low, (low + high) / 2, high]:
        f.text(82, y(v) + 5, f"{v:g}%", 16, anchor="end")
        f.line(95, y(v), 1006, y(v))
    for i, v in enumerate(score):
        if i:
            f.line(x(i - 1), y(score[i - 1]), x(i), y(v), COLORS[0], 3)
        f.dot(x(i), y(v), COLORS[0], 6)
        f.text(x(i), y(v) - 16, f"{v:.2f}%", 18, COLORS[0], 650, "middle")
        f.text(x(i), 356, f"{rows[i]['tokens']/1e9:.3f}B", 17, INK, 550, "middle")
    f.line(41, 381, 1036, 381)
    f.text(41, 420, "Between adjacent checkpoints", 20, INK, 650)
    for x0, k, c in ((555, "Wrong to right", COLORS[2]), (793, "Right to wrong", COLORS[1])):
        f.line(x0, 414, x0 + 27, 414, c, 9)
        f.text(x0 + 38, 420, k, 17, c, 600)
    bound = max(1, max(max(r["gain"], r["loss"]) for r in effects))
    for i, r in enumerate(effects):
        left = x(i) + 24
        for j, (k, c) in enumerate((("gain", COLORS[2]), ("loss", COLORS[1]))):
            yy = 466 + 43 * j
            end = left + 114 * r[k] / bound
            f.line(left, yy, end, yy, c, 14)
            f.text(end + 8, yy + 6, f"{r[k]:,}", 17, c, 650)
        f.text(left + 78, 555, f"{r['delta']*100:+.2f} points", 17, INK, 600, "middle")
        if i:
            f.line(left - 24, 447, left - 24, 564)
    f.line(41, 585, 1036, 585)
    f.text(
        41,
        616,
        "Only the five saved checkpoints are shown. The spacing marks successive observations and the labels give input positions.",
        16,
    )
    f.save(out / "trajectory.svg")


def row_figure(data, out):
    rows = data.get("row_traces", [])
    if not rows:
        return
    groups = sorted({r["original_step"] for r in rows})
    if len(groups) != 2:
        raise ValueError("expected two groups")
    top = max(2, math.ceil(max(r["norm"] for r in rows)))
    f = Figure(
        690,
        "What happens when a long document spans more updates?",
        "Each panel shows gradient norms over 64 updates. Colored strips mark batches containing the selected fragment.",
    )
    for j, original in enumerate(groups):
        xx = 103 + j * 505
        f.text(
            xx - 16,
            139,
            f"{'Wikipedia' if j==0 else 'OpenWebMath'} · original step {original:,}",
            21,
            INK,
            650,
        )
        for variant in (False, True):
            block = [r for r in rows if r["original_step"] == original and r["interleaved"] == variant]
            if len(block) != 64 or any(r["step"] != block[0]["step"] + k for k, r in enumerate(block)):
                raise ValueError("missing updates in row chart")
            y0 = 324 + int(variant) * 238
            color = COLORS[int(variant)]
            hi = max(block, key=lambda x: x["norm"])
            concentration = max(r["fraction"] for r in block)
            f.text(xx - 16, y0 - 145, "Interleaved" if variant else "Original order", 18, color, 650)
            f.text(
                xx + 408,
                y0 - 145,
                f"Peak {hi['norm']:.2f}  ·  Max share {concentration:.2%}",
                16,
                INK,
                550,
                "end",
            )
            grid = sorted({0, 1, top})
            for threshold in grid:
                gy = y0 - 122 * threshold / top
                f.line(
                    xx - 3,
                    gy,
                    xx + 408,
                    gy,
                    GRAY if threshold == 1 else LINE,
                    1.5,
                    "6 4" if threshold == 1 else "",
                )
                f.text(xx - 12, gy + 5, threshold, 15, anchor="end")
            for k, item in enumerate(block):
                x = xx + 6.375 * k
                y = y0 - 122 * item["norm"] / top
                if item["document_labels"]:
                    f.line(x - 3.2, y0 + 11, x + 3.2, y0 + 11, color, 7)
                if k:
                    f.line(x - 6.375, y0 - 122 * block[k - 1]["norm"] / top, x, y, color, 2)
                if item is hi:
                    f.dot(x, y, color, 4)
            for k in (0, 32, 63):
                f.text(xx + 6.375 * k, y0 + 38, f"{block[k]['step']:,}", 15, anchor="middle")
    f.line(42, 622, 1035, 622)
    f.text(
        42,
        650,
        "The dashed line marks clipping at 1. Max share is the largest fraction of one batch’s labels from this fragment.",
        16,
    )
    f.text(
        42,
        674,
        "Each sequence retains its original inputs and labels. The order of the optimizer updates changes.",
        16,
    )
    f.save(out / "spread.svg")


def spike_figure(data, out):
    rows = data.get("attributions", [])
    original = [r for r in rows if r["weights"] == 750]
    before = [r for r in rows if r["weights"] != 750]
    if not original or not before:
        return
    rows = original + before
    f = Figure(
        618,
        "How much of the gradient came from one document?",
        "Each row replays a batch with fixed weights. All three gradients use the same number of labels as denominator.",
    )
    f.text(42, 137, "Weights", 18, INK, 650)
    f.text(202, 137, "Batch", 18, INK, 650)
    f.text(300, 137, "Share", 18, INK, 650)
    f.text(432, 137, "Gradient norm before clipping · log scale", 18, INK, 650)
    for x, label, c in (
        (432, "Full", INK),
        (535, "Largest document", COLORS[1]),
        (780, "Remaining labels", COLORS[0]),
    ):
        f.dot(x, 170, c, 5)
        f.text(x + 15, 176, label, 17, c, 500)
    fields = ["norm", "main", "remaining"]
    raw = [r[k] for r in rows for k in fields]
    start = math.floor(math.log10(min(raw)))
    end = math.ceil(math.log10(max(raw)))

    def pos(v):
        return 432 + 582 * (math.log10(v) - start) / (end - start)

    for i in range(start, end + 1):
        z = 10**i
        f.line(pos(z), 195, pos(z), 512)
        f.text(pos(z), 539, f"{z:g}", 16, GRAY, 400, "middle")
        if i < end:
            for j in (2, 5):
                f.line(pos(z * j), 195, pos(z * j), 512, LINE, 1, "3,5")
    f.line(42, 411, 1040, 411)
    for idx, r in enumerate(rows):
        y = 215 + idx * 43 + (13 if idx >= 5 else 0)
        heavy = r["step"] in (821, 1206)
        f.text(42, y + 6, f"{r['name'][:3].upper()}  ·  {r['weights']:,}", 18, INK, 500)
        f.text(202, y + 6, f"{r['step']:,}", 18, INK, 650 if heavy else 400)
        f.text(300, y + 6, f"{r['main_labels']/r['labels']:.1%}", 18)
        for offset, key, c in zip((-7, 0, 7), fields, (INK, COLORS[1], COLORS[0]), strict=True):
            f.dot(pos(r[key]), y + offset, c, 5)
    f.text(
        42,
        578,
        "The share counts labels in the largest document. G08 uses one checkpoint. G09 uses the weights from one step earlier.",
        16,
    )
    f.text(
        42,
        601,
        "The component vectors add before taking norms. Their lengths need not add to the full norm.",
        16,
    )
    f.save(out / "gradients.svg")


def final_intervals(data, out):
    rows = [r for r in data.get("final_tests", []) if r["role"] in ("scratch", "derivative")]
    if not rows:
        return
    trials = {(r["role"], r["task"]): r for r in rows}
    groups = [("scratch", "From scratch", COLORS[0]), ("derivative", "From the release", COLORS[1])]
    topics = [("science", "Science mean"), ("gsm8k", "GSM8K"), ("math500", "MATH-500")]
    cells = [trials[key, topic] for key, _, _ in groups for topic, _ in topics]
    left = min(-1.0, *[100 * r.get("wide_low", r["low"]) for r in cells])
    right = max(1.0, *[100 * r.get("wide_high", r["high"]) for r in cells])
    tick = next((v for v in (1, 2, 2.5, 5, 10, 20, 25, 50) if (right - left) / v <= 8), 50)
    low = math.floor(left / tick)
    high = math.ceil(right / tick)

    def x(v):
        return 245 + 626 * (v / tick - low) / (high - low)

    f = Figure(
        641,
        "How far did one checkpoint get?",
        "Change in accuracy from the public release, in percentage points. Each challenger uses one set of weights.",
    )
    f.text(244, 130, "← Lower accuracy", 17, GRAY)
    f.text(871, 130, "Higher accuracy →", 17, GRAY, 400, "end")
    f.text(1034, 130, "Change", 17, GRAY, 600, "end")
    for i in range(low, high + 1):
        xx = x(tick * i)
        f.line(xx, 151, xx, 513, INK if i == 0 else LINE, 1.5 if i == 0 else 1)
        f.text(xx, 542, format(tick * i, "g"), 16, GRAY, 500, "middle")
    for j, (key, label, color) in enumerate(groups):
        y0 = 166 + j * 184
        f.text(42, y0, label, 18, color, 650)
        for i, (topic, title) in enumerate(topics):
            r = trials[key, topic]
            y = y0 + 42 + 50 * i
            f.text(42, y + 6, title, 18, INK, 500)
            if "wide_low" in r:
                f.line(x(100 * r["wide_low"]), y, x(100 * r["wide_high"]), y, color, 1.6)
                for k in ("wide_low", "wide_high"):
                    pos = x(100 * r[k])
                    f.line(pos, y - 4, pos, y + 4, color, 1.6)
            f.line(x(100 * r["low"]), y, x(100 * r["high"]), y, color, 5)
            mid = x(100 * r["delta"])
            f.dot(mid, y, "#FCFCF8", 8)
            f.dot(mid, y, color, 6)
            f.text(1034, y + 6, f"{100*r['delta']:+.2f}", 19, color, 650, "end")
    f.line(42, 566, 1038, 566)
    f.text(
        42,
        594,
        "Thick bars show 95% paired intervals. Thin extensions adjust for four comparisons on the two primary measures.",
        16,
    )
    f.text(
        42,
        620,
        "Science averages ARC-Easy, normalized ARC-Challenge and SciQ. Math uses a single greedy answer per question.",
        16,
    )
    f.save(out / "outcomes.svg")


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    data = assemble()
    compact_curve(data["occupancy"][:20], out)
    for chart in (
        shares,
        throughput,
        curves,
        routing,
        routing_map,
        pair_penalty,
        order_curves,
        cache_speed,
        rates,
        rate_confirmation,
        spike_figure,
        row_figure,
        horizon_figure,
        trajectory,
        continuation_chart,
        intervention_chart,
        repeat_chart,
        retention_chart,
        solution_chart,
        practice_chart,
        movement_chart,
        lesson_chart,
        budget_chart,
        penalty_chart,
        visit_chart,
        final_intervals,
    ):
        chart(data, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    export(ap.parse_args().out)
