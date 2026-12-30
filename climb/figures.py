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
    runs = runs[:5]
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


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    data = assemble()
    for chart in (shares, throughput, curves):
        chart(data, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    export(ap.parse_args().out)
