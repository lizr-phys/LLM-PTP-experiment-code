"""Draw the batch-by-context heatmaps from the matched request ledger."""

import csv
from math import ceil
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import StrMethodFormatter


HERE = Path(__file__).resolve().parent
PANELS = (
    ("gpt2_small", "GPT-2-small", 12, (4, 8, 16), (128, 480)),
    ("llama2_7b", "Llama2-7B", 32, (2, 8), (256, 1024)),
)
REGULAR = FontProperties(fname="C:/Windows/Fonts/Deng.ttf")
BOLD = FontProperties(fname="C:/Windows/Fonts/Dengb.ttf")
INK = "#182C40"
MUTED = "#455B6B"
RULE = "#D6E0E8"


def load_grid():
    expected = {(model, b, c): layers for model, _, layers, batches, contexts in PANELS
                for b in batches for c in contexts}
    results = {}
    with (HERE / "paired-scalability.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["model"], int(row["batch"]), int(row["context"]))
            if key not in expected or key in results:
                raise ValueError(f"Unexpected experiment row: {key}")
            if (int(row["output_steps"]) != 32 or int(row["completed_tasks"]) != key[1] * 32
                    or int(row["layers"]) != expected[key]):
                raise ValueError(f"Workload mismatch: {key}")
            fields = ("paise_ticks", "guarded_ticks", "shared_prefill_ticks",
                      "paise_request_ticks", "guarded_request_ticks")
            paise_decode, candidate_decode, prefill, paise, candidate = (int(row[f]) for f in fields)
            if (min(paise_decode, candidate_decode, prefill) <= 0
                    or paise != paise_decode + prefill or candidate != candidate_decode + prefill):
                raise ValueError(f"Request timing does not reconcile: {key}")
            results[key] = paise / candidate
            print(*key, f"{results[key]:.9f}x")
    if not results:
        raise ValueError("No qualified workload pairs")
    return results


def render(results):
    ratios = list(results.values())
    delta = max(abs(x - 1) for x in ratios)
    step = 0.01 if delta <= 0.06 else 0.02 if delta <= 0.12 else 0.05
    intervals = max(2, ceil(delta / step))
    top = 1 + step * intervals
    bottom = 1 - step * intervals if min(ratios) < 1 - step / 2 else 1
    ticks = [1 + i * step for i in range(-intervals if bottom < 1 else 0, intervals + 1)]
    warm = ("#AE581F", "#F2F6F9", "#0B5195")
    cmap = LinearSegmentedColormap.from_list("speedup", warm if bottom < 1 else warm[1:])
    cmap.set_bad("#E8EBEF")
    cmap.set_under("#F3EBE4")
    norm = Normalize(bottom, top)

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(183 / 25.4, 124 / 25.4), facecolor="white")
    fig.text(0.089, 0.924, "Speedup by batch size and context", fontproperties=BOLD, fontsize=19, color=INK)
    fig.text(0.089, 0.863, "Request latency   ·   32 steps per sequence   ·   PAISE = 1×",
             fontproperties=REGULAR, fontsize=10, color=MUTED)

    for panel_index, (model, name, layers, batches, contexts) in enumerate(PANELS):
        x = (0.089, 0.516)[panel_index]
        width = 0.358
        ax = fig.add_axes((x, 0.262, width, 0.475))
        fig.text(x, 0.770, f"{name}  ·  {layers} layers", fontproperties=BOLD, fontsize=12, color=INK)
        values = np.array([[results.get((model, batch, context), np.nan) for context in contexts]
                           for batch in batches])
        ax.pcolormesh(np.arange(len(contexts) + 1), np.arange(len(batches) + 1),
                      np.ma.masked_invalid(values), cmap=cmap, norm=norm, shading="flat",
                      edgecolors="white", linewidth=0.95)
        ax.set_xlim(0, len(contexts))
        ax.set_ylim(len(batches), 0)
        ax.set_xticks(np.arange(len(contexts)) + 0.5, [str(c) for c in contexts])
        ax.set_yticks(np.arange(len(batches)) + 0.5, [str(b) for b in batches])
        ax.tick_params(length=0, pad=5, labelsize=9, labelcolor=MUTED)
        for spine in ax.spines.values():
            spine.set_color(RULE)
            spine.set_linewidth(0.65)
        for i, row in enumerate(values):
            for j, speedup in enumerate(row):
                if np.isnan(speedup):
                    ax.text(j + 0.5, i + 0.5, "Missing", ha="center", va="center", color=MUTED,
                            fontproperties=REGULAR, fontsize=9)
                    continue
                red, green, blue, _ = cmap(norm(speedup))
                luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                text_color = "white" if luma < 0.51 else INK
                digits = 5 if round(float(speedup), 3) == 1.0 and speedup != 1.0 else 3
                ax.text(j + 0.5, i + 0.5, f"{speedup:.{digits}f}×", ha="center", va="center",
                        fontproperties=BOLD, fontsize=15, color=text_color)

    fig.text(0.029, 0.500, "Batch size", ha="center", va="center", rotation=90,
             fontproperties=REGULAR, fontsize=10, color=INK)
    fig.text(0.482, 0.162, "Initial context (tokens)", ha="center",
             fontproperties=REGULAR, fontsize=10, color=INK)
    cax = fig.add_axes((0.908, 0.262, 0.017, 0.475))
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=ticks,
                       format=StrMethodFormatter("{x:.2f}×"), extend="min" if min(ratios) < bottom else "neither")
    bar.outline.set_linewidth(0.55)
    bar.outline.set_edgecolor(RULE)
    cax.tick_params(labelsize=7.5, colors=MUTED, length=2.2, pad=2.5)

    fig.add_artist(plt.Line2D((0.089, 0.972), (0.124, 0.124), transform=fig.transFigure, color=RULE, lw=0.6))
    fig.text(0.089, 0.090, "Speedup = PAISE time / scheduler time. Request latency includes prefill, decoding, KV layout and any route lookup.",
             fontproperties=REGULAR, fontsize=8, color=MUTED)
    fig.text(0.089, 0.058, "PAISE reserves 1024 tokens for GPT-2 and either 512 or 2048 for Llama 2, depending on context.",
             fontproperties=REGULAR, fontsize=8, color=MUTED)
    fig.text(0.089, 0.026, "Full-decoder timing replay combines native PIMSimulator samples and GPU model estimates.",
             fontproperties=REGULAR, fontsize=8, color=MUTED)
    fig.savefig(HERE / "paise-scalability-heatmap.png", dpi=300)
    fig.savefig(HERE / "paise-scalability-heatmap.pdf")
    plt.close(fig)


if __name__ == "__main__":
    render(load_grid())
