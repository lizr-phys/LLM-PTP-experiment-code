"""Render the paired PAISE latency comparison from the accepted Fig. 7 ledger."""

import argparse
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


OUTPUT = Path(__file__).resolve().parent
SOURCE = OUTPUT.parents[1] / (
    "PAISE/handoff/scheduling-native-20261123-7pudSb/full-pairs-and-layer-traces/"
    "request-boundary/journal-evidence-20261124/journal-evidence-20261124/"
    "fig7-decoding-and-request.csv"
)
MODELS = {"gpt2_small": ("GPT-2-small", 12), "llama2_7b": ("Llama2-7B", 32)}
SCOPES = {"decode_plus_layout": "Decoding + one KV placement", "whole_request": "Full request with prefill"}
TICKS_PER_MS = 1_200_000_000
INK = "#102F42"
MUTED = "#3D5767"
RULE = "#B9CED7"
REGULAR = FontProperties(fname="C:/Windows/Fonts/Deng.ttf")
BOLD = FontProperties(fname="C:/Windows/Fonts/Dengb.ttf")


def read_cells(source):
    pairs = defaultdict(dict)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["evidence"] != "validated_primary_scope" or row["method"] not in ("paise", "candidate"):
                continue
            key = (row["model"], row["metric_scope"], row["input"])
            if row["method"] in pairs[key]:
                raise ValueError(f"Duplicate method for {key}")
            pairs[key][row["method"]] = row

    values = defaultdict(list)
    for (model, scope, input_id), pair in pairs.items():
        if set(pair) != {"paise", "candidate"}:
            raise ValueError(f"Incomplete pair for {model}, {scope}, {input_id}")
        baseline, candidate = pair["paise"], pair["candidate"]
        fields = ("batch", "context", "steps")
        shape = tuple(int(baseline[field]) for field in fields)
        paise_ticks = int(baseline["method_ticks"])
        elapsed_ticks = int(candidate["method_ticks"])
        if shape != tuple(int(candidate[field]) for field in fields):
            raise ValueError(f"Workload mismatch for {model}, {scope}, {input_id}")
        if min(paise_ticks, elapsed_ticks, *shape) <= 0 or any(
            int(row["paise_ticks"]) != paise_ticks for row in pair.values()
        ):
            raise ValueError(f"Invalid timing for {model}, {scope}, {input_id}")
        speedup = paise_ticks / elapsed_ticks
        if not isclose(speedup, float(candidate["speedup_vs_paise_fig7"]), rel_tol=0, abs_tol=5.1e-10):
            raise ValueError(f"Fig. 7 ratio mismatch for {model}, {scope}, {input_id}")
        values[model, scope].append((shape, paise_ticks, elapsed_ticks))

    if set(values) != {(model, scope) for model in MODELS for scope in SCOPES}:
        raise ValueError("Expected the four accepted model and latency-scope combinations")
    cells = {}
    for key, observations in values.items():
        if len(observations) != 2 or observations[0] != observations[1]:
            raise ValueError(f"Expected two inputs with identical modeled timing for {key}")
        cells[key] = observations[0]
        print(f"{key[0]} {key[1]}: {observations[0][1] / observations[0][2]:.9f}x")
    return cells


def render(cells, output_dir):
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(183 / 25.4, 183 / 25.4), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def label(x, y, value, size, *, bold=False, color=INK, align="left"):
        ax.text(x, y, value, fontsize=size, fontproperties=BOLD if bold else REGULAR,
                color=color, ha=align, va="center")

    label(0.055, 0.947, "Scheduling speedup over PAISE", 22, bold=True)
    label(0.055, 0.900, "Speedup = PAISE latency / scheduler latency", 10.5, color=MUTED)

    palette = LinearSegmentedColormap.from_list("speedup", ("#F2F8FA", "#88C8D7"))
    norm = Normalize(vmin=1.00, vmax=1.20)
    left, bottom, side, gap = 0.322, 0.213, 0.300, 0.020
    for col, heading in enumerate(SCOPES.values()):
        x = left + col * (side + gap)
        label(x + side / 2, 0.859, heading, 11, bold=True, align="center")

    for row_index, (model, (name, layers)) in enumerate(MODELS.items()):
        y = bottom + (1 - row_index) * (side + gap)
        shape = cells[model, "decode_plus_layout"][0]
        batch, context, steps = shape
        label(0.055, y + side * 0.66, name, 14, bold=True)
        label(0.055, y + side * 0.48, f"Batch {batch} · Initial context {context:,}", 9.5, color=MUTED)
        label(0.055, y + side * 0.37, f"{steps} steps · {layers} layers", 9.5, color=MUTED)

        for col, scope in enumerate(SCOPES):
            x = left + col * (side + gap)
            cell_shape, paise_ticks, elapsed_ticks = cells[model, scope]
            if cell_shape != shape:
                raise ValueError(f"Workload changed between latency scopes for {model}")
            speedup = paise_ticks / elapsed_ticks
            face = palette(norm(speedup))
            ax.add_patch(Rectangle((x, y), side, side, facecolor=face, edgecolor=RULE, linewidth=0.65))
            label(x + side / 2, y + side * 0.66, f"{speedup:.3f}×", 29, bold=True, align="center")
            ax.hlines(y + side * 0.45, x + side * 0.09, x + side * 0.91,
                      color=INK, linewidth=0.55, alpha=0.24)
            for frac, method, ticks in ((0.26, "PAISE", paise_ticks), (0.74, "Scheduler", elapsed_ticks)):
                label(x + side * frac, y + side * 0.33, method, 9, color=MUTED, align="center")
                label(x + side * frac, y + side * 0.23, f"{ticks / TICKS_PER_MS:,.2f} ms", 10, align="center")
            label(x + side / 2, y + side * 0.23, "→", 10, color=MUTED, align="center")

    label(0.055, 0.166, "PAISE = 1×", 9.5, color=MUTED)
    cax = fig.add_axes((left, 0.157, 2 * side + gap, 0.018))
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=palette), cax=cax,
                            orientation="horizontal", ticks=(1.00, 1.05, 1.10, 1.15, 1.20),
                            format=mpl.ticker.StrMethodFormatter("{x:.2f}×"))
    colorbar.outline.set_edgecolor(RULE)
    colorbar.outline.set_linewidth(0.6)
    cax.tick_params(labelsize=8, length=2.3, width=0.6, pad=3, colors=MUTED)

    ax.hlines(0.102, 0.055, 0.942, color=RULE, linewidth=0.55)
    label(0.055, 0.077, "The baseline reconstructs PAISE Algorithm 1 under matched conditions using the GPU model and native PIM samples.",
          8.1, color=MUTED)
    label(0.055, 0.048, "GPT-2 generates tokens with pretrained weights. Llama 2 uses seeded weights and a fixed token history.",
          8.1, color=MUTED)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "paise-speedup-matrix.png", dpi=300)
    fig.savefig(output_dir / "paise-speedup-matrix.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(read_cells(args.source), args.output_dir)


if __name__ == "__main__":
    main()
