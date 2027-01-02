"""Redraw the journal figures from the local experiment archive."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.container import BarContainer, ErrorbarContainer
import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "data"

import panels as archived


# Physical sizes measured in the original ICCD PDF after LaTeX scaling.
COLUMN_PT = 205.86  # 0.82 of the IEEEtran column.
WIDE_PT = 401.04    # 0.78 of the two-column text block.
BAR_WIDTH_PT = 12.6
TICK_PT = 4.5
VALUE_PT = 3.6
TITLE_PT = 5.5
BAR_GAP_PT = 0.74
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": TICK_PT,
    "font.weight": "normal",
    "axes.labelsize": 5.1,
    "axes.labelweight": "bold",
    "axes.titlesize": TITLE_PT,
    "axes.titleweight": "bold",
    "axes.titlepad": 2.8,
    "axes.labelpad": 2.2,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.42,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "#ffffff",
    "grid.color": "#b0b0b0",
    "grid.alpha": 0.55,
    "grid.linewidth": 0.28,
    "grid.linestyle": "--",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.labelsize": TICK_PT,
    "ytick.labelsize": TICK_PT,
    "xtick.major.size": 2,
    "ytick.major.size": 2,
    "xtick.major.width": 0.42,
    "ytick.major.width": 0.42,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "legend.fontsize": 3.9,
    "legend.framealpha": 1,
    "legend.fancybox": False,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#000000",
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 0.95,
    "legend.borderpad": 0.3,
    "hatch.linewidth": 0.3,
    "pdf.fonttype": 42,
    "figure.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
}


def source_data(*keys):
    data = {}
    for key in keys:
        path = archived.SOURCES[key]
        with path.open(encoding="utf-8-sig", newline="") as source:
            data[key] = json.load(source) if path.suffix == ".json" else list(csv.DictReader(source))
    return data


def validation_rows(study, name):
    """Read the measured pairs, never the pilot interpolation or a plotting cache."""
    path = ARCHIVE / "experiments" / study / "analysis" / (name + ".csv")
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    return sorted(rows, key=lambda row: int(row["peers"]))


def finish_style(fig):
    for ax in fig.axes:
        ax.tick_params(axis="both", labelsize=TICK_PT)
        for bars in ax.containers:
            if isinstance(bars, BarContainer):
                for bar in bars:
                    bar.set_linewidth(0.42)
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_linewidth(0.42)
    for legend in fig.legends:
        legend.get_frame().set_linewidth(0.42)


def panel_box(fig, x, y, width, height):
    page_w, page_h = fig.get_size_inches() * 72
    return x / page_w, y / page_h, width / page_w, height / page_h


def reference_line(ax, y):
    ax.axhline(y, color="#6e6e6e", linestyle="--", linewidth=0.4, zorder=1.2)


def resize_bars(ax, width_pt=BAR_WIDTH_PT):
    lower, upper = ax.get_xlim()
    axis_width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    width = (upper - lower) * width_pt / axis_width_pt
    for series in ax.containers:
        if isinstance(series, BarContainer):
            for bar in series:
                bar.set_x(bar.get_x() + (bar.get_width() - width) / 2)
                bar.set_width(width)


def annotate_bar(ax, bar, label):
    height = bar.get_height()
    xpos = bar.get_x() + bar.get_width() / 2
    end = bar.get_y() + height
    return ax.annotate(
        label, (xpos, end), xytext=(0, BAR_GAP_PT if height >= 0 else -BAR_GAP_PT),
        textcoords="offset points", ha="center",
        va="baseline" if height >= 0 else "top",
        fontsize=VALUE_PT, fontweight="bold",
    )


def reuse_bar_labels(ax):
    labels = list(ax.texts)
    rectangles = [
        rect for container in ax.containers if isinstance(container, BarContainer)
        for rect in container
    ]
    for label, bar in zip(labels, rectangles, strict=True):
        value = label.get_text()
        label.remove()
        annotate_bar(ax, bar, value)


def motivation():
    path = archived.MOTIVATION / "plot" / "layout-preparation-shares.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(COLUMN_PT / 72, 202 / 72))
    a = fig.add_axes(panel_box(fig, 26, 137, 175, 44))
    b = fig.add_axes(panel_box(fig, 26, 78, 175, 35))
    c = fig.add_axes(panel_box(fig, 26, 17, 175, 36))

    archived.panel(a, "a", "GPU-side layout adaptation", "Share of decoding\ntime (%)")
    positions = np.r_[0:4, 5:9, 10:14]
    fields = ("layout_preparation_percent", "fused_reduction_layout_percent", "fused_masked_merge_percent")
    bottom = np.zeros(len(rows))
    for field, style in zip(fields, archived.NEUTRALS, strict=True):
        heights = np.array([float(row[field]) for row in rows])
        archived.bars(a, positions, heights, style, width=0.71, bottom=bottom)
        bottom += heights
    a.set(ylim=(0, 32), xlim=(-0.8, 13.8), xticks=positions,
          xticklabels=["B1", "B2", "B4", "B8"] * 3, yticks=[0, 10, 20, 30])
    resize_bars(a, 10.4)
    groups = dict.fromkeys((row["context"], row["gpu_bandwidth_GBs"]) for row in rows)
    for index, (context, bandwidth) in enumerate(groups):
        a.text(1.5 + index * 5, -0.215, f"S{context}, {bandwidth} GB/s",
               transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=TICK_PT)
    archived.legend(a, handles=archived.swatches(
        archived.NEUTRALS, ("Layout prep.", "Fused reduction", "Masked merge")
    ), loc="lower center", bbox_to_anchor=(0.5, 1.24), ncol=3, borderaxespad=0)

    # Plot the first K append. Check the imbalance against all 512 native
    # receipts before displaying this single update. Column 1 counts writes.
    probe = (ARCHIVE / "experiments" / "10-k-write-distribution" / "results"
             / "gpt2_small-b8-k1024-p512-1024-s88731")
    with np.load(probe / "bank_counts.npz", allow_pickle=False) as raw:
        assert raw["fields"].tolist()[1] == "write"
        counts = raw["counts"][:, :, :, 1].sum(axis=2)
    assert counts.shape == (512, 64)
    assert np.all(counts.sum(axis=1) == 384)
    assert np.all((counts > 0).sum(axis=1) == 4)
    assert np.all(counts[counts > 0] == 96)
    writes = counts[0]
    active = np.flatnonzero(writes)
    archived.panel(b, "b", "K writes under a fixed mapping", "K writes")
    bars = b.bar(active, writes[active], width=0.94, edgecolor="black",
                 color="#d62728", linewidth=0.42, zorder=3)
    for bar in bars:
        annotate_bar(b, bar, f"{int(bar.get_height())}")
    mean = writes.mean()
    b.axhline(mean, color="#333333", ls="--", lw=0.54, zorder=2)
    b.text(32, mean + 3.2, f"Mean = {mean:.0f}", ha="center", va="bottom",
           fontsize=4.35, color="#222222")
    b.set(xlim=(-0.5, 63.5), ylim=(0, 112), xticks=[0, 8, 16, 24, 32, 40, 48, 56, 63],
          yticks=[0, 32, 64, 96], xlabel="HBM2-PIM channel ID")
    b.set_xticks(np.arange(64), minor=True)
    b.tick_params(axis="x", which="minor", length=1.0, width=0.24)

    # Resident valid K words, including the prefix. This is distinct from
    # single-step writes. Each K word has one address and is read back once.
    data = ARCHIVE / "experiments" / "11-k-layout-growth"
    series = []
    for case in ("L1536", "Lrepeat"):
        source = data / "results" / case
        design = json.loads((source / "design.json").read_text(encoding="utf-8"))
        assert (design["first"], design["end"], design["capacity"]) == (512, 1536, 1536)
        with np.load(source / "physical.npz", allow_pickle=False) as f:
            r = f["receipts"]
            assert r.shape == (1536, 64, 16) and np.array_equal(r, f["readback"])
            assert np.all(r.sum(axis=(1, 2)) == 256)
            series.append(r.sum(axis=2).cumsum(axis=0)[511:])
    valid = series[0]
    assert np.array_equal(valid, series[1])
    length = np.arange(512, 1537)
    cv = valid.std(axis=1, ddof=0) / valid.mean(axis=1)
    report = np.loadtxt(data / "analysis/L1536-curve.csv", delimiter=",", skiprows=1)
    assert np.array_equal(report[:, 0], length) and np.allclose(report[:, 5], cv, atol=1e-14, rtol=0)
    assert length[cv == 0].tolist() == [512, 1024, 1536]
    assert length[cv.argmax()] == 704 and np.sum(valid[704-512] == 4096) == 24
    archived.panel(c, "c", "K distribution as the cache grows", "Channel CV")
    c.set(xlim=(512, 1554), ylim=(0, 0.435), xticks=np.arange(512, 1537, 128),
          yticks=[0, 0.1, 0.2, 0.3, 0.4], xlabel="Sequence length")
    c.plot(length, cv, color="#d62728", linewidth=0.82, zorder=3)
    for ix in (int(cv.argmax()), 512+int(cv[512:].argmax())):
        c.plot(length[ix], cv[ix], "o", ms=2.25, mec="black", mew=0.32,
               mfc="#d62728", zorder=4)
        c.annotate(f"({length[ix]}, {cv[ix]:.3f})", (length[ix], cv[ix]),
                   xytext=(0, 1.8), textcoords="offset points", fontsize=3.8,
                   ha="center", va="bottom", fontweight="bold")
    finish_style(fig)
    return fig


def contention():
    """Figure 3 compares AB and ABC at the first change of device."""
    rows = validation_rows("09-ABC-contention-sweep", "C-feedback")
    row, = (r for r in rows if int(r["peers"]) == 12)
    step, layer = int(row["first_difference_step"]), int(row["first_difference_layer"])
    threshold = float(row["eta_cutoff"])
    fixed, remapped = (float(row[f"{arm}_eta_before"]) for arm in ("110", "111"))
    if not remapped < threshold <= fixed or (row["110_resource"], row["111_resource"]) != ("gpu", "pim"):
        raise ValueError("Expected a GPU-to-PIM change at the first differing call")

    # The archive reports savings. Panel (b) shows remapped time minus fixed time.
    wait = float(row["extra_link_wait_us"])
    other = -float(row["non_congestion_time_saved_us"])
    delta = -float(row["net_decode_saved_us"])
    np.testing.assert_allclose(wait + other, delta, rtol=0, atol=1e-9)

    fig = plt.figure(figsize=(470 / 72, 286 / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 470), ylim=(286, 0))
    ax.set_axis_off()
    black, red = "#111111", "#c82525"

    def label(x, y, text, *, bold=False, color=black, size=16, align="center"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                family="Helvetica", weight="bold" if bold else "normal")

    cutoff_x = 215
    label(cutoff_x, 14, f"Threshold {threshold:.4f}")
    ax.plot([cutoff_x, cutoff_x], [26, 103], color=black, lw=1.6, ls=(0, (3, 2)))
    for y, name, arm, eta, marker, color in (
        (45, "Fixed", "110", fixed, "o", black),
        (86, "Remapped", "111", remapped, "s", red),
    ):
        x = cutoff_x + (eta - threshold) * 32000
        ax.plot([96, 413], [y, y], lw=1, color="#bebebe")
        ax.plot(x, y, marker=marker, ms=10, mfc=color, mec=black, mew=1.4)
        label(46, y, name)
        label(x - 12, y - 14, f"{eta:.4f}", align="right", bold=True, color=color)
        label(445, y, row[f"{arm}_resource"].upper(), bold=True, color=color)
    label(235, 116, f"(a) Device choice at step {step}, layer {layer}", bold=True, size=17)

    zero = 225
    scale = 160 / max(abs(wait), abs(other), abs(delta))
    ax.plot([zero, zero], [137, 253], lw=1.5, color=black)
    for y, name, value, fill in (
        (154, "Link waiting", wait, "#cccccc"),
        (194, "Other costs", other, "white"),
        (234, "Net change", delta, red),
    ):
        width = value * scale
        ax.barh(y, width, left=zero, height=20, color=fill, edgecolor=black, linewidth=1.4)
        label(54, y, name)
        label(zero + max(width, 0) + 13, y, f"{value:+.2f}", align="left", bold=True)
    label(235, 271, "(b) Decoding time: remapped minus fixed (µs)", bold=True, size=17)
    return fig


def horizontal():
    rows = archived.horizontal_rows(source_data("horizontal"))
    colors = (archived.WHITE, archived.GRAY, "#757575", archived.RED)
    labels = ["GPU-only", "PAISE", "AttAcc\nplacement", "LLM-PTP"]
    phases = (
        ("prefill_ticks", "Prefill", "..."),
        ("prep_ticks", "Init.", "///"),
        ("decode_ticks", "Decode", "xx"),
    )
    x = np.arange(len(rows))
    fig = plt.figure(figsize=(COLUMN_PT / 72, 164 / 72))
    a = fig.add_axes(panel_box(fig, 26, 94, 175, 55))
    b = fig.add_axes(panel_box(fig, 26, 16, 175, 54))

    archived.panel(a, "a", "Request Latency", "Latency (ms)")
    bottom = np.zeros(len(rows))
    for field, _, hatch in phases:
        heights = np.array([row[field] / archived.TICKS_PER_MS for row in rows])
        rectangles = archived.bars(a, x, heights, (archived.WHITE, hatch), width=0.24, bottom=bottom)
        for rect, color in zip(rectangles, colors, strict=True):
            rect.set_facecolor(color)
        bottom += heights
    for row, rect in zip(rows, rectangles, strict=True):
        annotate_bar(a, rect, f"{row['total_ticks'] / archived.TICKS_PER_MS:.3f}")
    a.set(ylim=(0, 96), xlim=(-0.48, 3.48), yticks=range(0, 81, 20), xticks=x, xticklabels=labels)
    archived.legend(a, handles=archived.swatches(
        [(archived.WHITE, hatch) for _, _, hatch in phases], [name for _, name, _ in phases]
    ), ncol=3, loc="upper center")
    resize_bars(a)

    archived.panel(b, "b", "Speedup over GPU-only", "Speedup (×)")
    reference_line(b, 1)
    speedup = (
        ("decode_ticks", -0.212, "xx", "Decode"),
        ("total_ticks", 0.212, "\\\\\\", "Whole request"),
    )
    for xpos, row, color in zip(x, rows, colors, strict=True):
        for field, delta, hatch, _ in speedup:
            ratio = rows[0][field] / row[field]
            rect, = archived.bars(b, [xpos + delta], [ratio], (color, hatch), width=0.24)
            annotate_bar(b, rect, f"{ratio:.3f}")
    b.set(ylim=(0, 1.38), xlim=(-0.48, 3.48), yticks=(0, 0.25, 0.5, 0.75, 1, 1.25),
          xticks=x, xticklabels=labels)
    b.set_yticklabels(["0", "0.25", "0.5", "0.75", "1", "1.25"])
    lower, upper = b.get_ylim()
    height_pt = b.get_position().height * fig.get_figheight() * 72
    for label in b.texts:
        # Mask the guide where its height crosses an annotation's glyphs.
        gap_pt = (1 - label.xy[1]) * height_pt / (upper - lower)
        if BAR_GAP_PT < gap_pt < BAR_GAP_PT + VALUE_PT:
            label.set_bbox({"facecolor": archived.WHITE, "edgecolor": "none", "pad": 0.18})
    archived.legend(b, handles=archived.swatches(
        [(archived.WHITE, hatch) for _, _, hatch, _ in speedup], [name for _, _, _, name in speedup]
    ), ncol=2, loc="upper left", borderaxespad=0)
    resize_bars(b)
    finish_style(fig)
    return fig


def feedback_sweep(ax):
    rows = validation_rows("09-ABC-contention-sweep", "B-comparison")
    peers = [int(row["peers"]) for row in rows]
    assert peers == [0, 4, 8, 12, 13, 14, 16]
    assert all(int(row["AS_total"]) == 384 for row in rows)
    archived.panel(ax, "b", "Decoding under link contention", "Latency reduction (%)")
    ax.set_title(ax.get_title(), pad=2.8)
    ax.set(xlim=(-0.7, 16.9), ylim=(-1.7, 11.8), xticks=peers,
           yticks=(0, 2, 4, 6, 8, 10), xlabel="Concurrent export streams")
    reference_line(ax, 0)
    # Use the true stream count. Discrete markers leave unsimulated loads blank.
    values = np.array([
        100 * (1 - float(row["decode_on_ms"]) / float(row["decode_off_ms"]))
        for row in rows
    ])
    np.testing.assert_allclose(values, [float(r["decode_reduction_pct"]) for r in rows],
                               atol=1e-9, rtol=0)
    ax.plot(peers, values, marker="o", ms=3.0, mec="black", mew=0.45,
            mfc=archived.RED, color="black", ls="none", zorder=4)
    for x, y in zip(peers, values, strict=True):
        dx, dy, ha = (0, 2.6, "center")
        if x in (13, 14):
            dx, dy, ha = -2.7, -1.1, "right"
        label = "≈0" if abs(y) < 0.0005 else f"{y:.{3 if abs(y) < 0.01 else 2}f}"
        label = label.replace("-", "−")
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="baseline", fontsize=VALUE_PT, weight="bold")


def ablation():
    fig = archived.mechanism_breakdown(source_data(
        "ingress", "remap", "k_service", "k_fixed", "k_remap",
    ))
    fig.set_size_inches(WIDE_PT / 72, 187 / 72)
    fig.texts[0].set(x=0.524, y=0.985, fontsize=TITLE_PT)
    fig.legends[0].set_bbox_to_anchor((0.524, 0.943))

    for ax, box in zip(fig.axes, (
        (25, 108, 164, 52),
        (231, 108, 164, 52),
        (25, 25, 164, 54),
        (231, 25, 164, 54),
    ), strict=True):
        ax.set_position(panel_box(fig, *box))
        ax.set_title(ax.get_title(), pad=2.8)
        if ax in fig.axes[:2]:
            # Widen the gaps within each group for three equal-height labels.
            for series, delta in zip(ax.containers, (-0.03, 0, 0.03), strict=True):
                for rect in series:
                    rect.set_x(rect.get_x() + delta)
            ax.set_xlim(-0.41, 2.41)
        if ax != fig.axes[2]:
            reuse_bar_labels(ax)

    ingress, query, feedback, remapping = fig.axes
    for ax in (ingress, query):
        ax.set(ylim=(0, 4.8), yticks=[0, 1, 2, 3, 4])
        reference_line(ax, 1)
    feedback_sweep(feedback)
    remapping.set(yticks=[0, 20, 40], xlim=(-0.45, 2.45))
    for ax in fig.axes:
        resize_bars(ax)
    finish_style(fig)
    return fig


def convergence():
    fig = archived.convergence(source_data("convergence"))
    fig.set_size_inches(COLUMN_PT / 72, 238 / 72)
    a, b = fig.axes
    a.set_position(panel_box(fig, 25, 173, 176, 53))
    b.set_position(panel_box(fig, 25, 97, 176, 47))
    a.set_yticks([20, 30, 40, 50])
    b.set_yticks(range(7))
    for ax in (a, b):
        ax.set_title(ax.get_title(), pad=2.8)
    a.lines[0].set_linewidth(0.6)
    a.lines[-1].set_linewidth(0.4)
    measured, = (part for part in a.containers if isinstance(part, ErrorbarContainer))
    markers, caps, intervals = measured.lines
    markers.set(markersize=2, markeredgewidth=0.55)
    for cap in caps:
        cap.set(markersize=2.4, markeredgewidth=0.5)
    for interval in intervals:
        interval.set_linewidth(0.45)
    note, = a.texts
    endpoint, label = note.xy, note.get_text()
    note.remove()
    a.annotate(label, endpoint, xytext=(9, -8), textcoords="offset points",
               va="top", fontsize=VALUE_PT, fontweight="bold",
               arrowprops={"arrowstyle": "-", "color": "#777777", "linewidth": 0.32})
    resize_bars(b, 9.5)
    c = fig.add_axes(panel_box(fig, 25, 17, 176, 49))
    rows = validation_rows("05-journal-validation", "iteration-load-summary")
    peers = [int(row["peers"]) for row in rows]
    assert peers == [0, 4, 8, 16] and all(int(row["warm_calls"]) == 96 for row in rows)
    styles = (archived.NEUTRALS[1], archived.PROPOSED)
    archived.panel(c, "c", "AS prediction under frozen placement", "MAPE (%)")
    c.set_title(c.get_title(), pad=2.8)
    for field, shift, style in zip(("warm_static_mape_pct", "warm_ema_mape_pct"),
                                   (-0.15, 0.15), styles, strict=True):
        bars = archived.bars(c, np.arange(4) + shift,
                             [float(row[field]) for row in rows], style)
        for bar in bars:
            annotate_bar(c, bar, f"{bar.get_height():.2f}")
    c.set(xlim=(-0.5, 3.5), ylim=(0, 81), yticks=[0, 20, 40, 60, 80],
          xticks=np.arange(4), xticklabels=peers, xlabel="Concurrent export streams")
    resize_bars(c)
    archived.legend(c, handles=archived.swatches(styles, ("Static", "EMA")),
                    ncol=2, loc="upper left")
    finish_style(fig)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE.parent / "build" / "plots")
    parser.add_argument("--only", nargs="+", choices=("motivation", "contention", "horizontal",
                                                     "ablation", "convergence"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in (
            ("motivation-layout-and-kv", motivation),
            ("key-remapping-contention", contention),
            ("hbm2-system-comparison", horizontal),
            ("three-mechanism-ablation", ablation),
            ("scheduler-coefficient-convergence", convergence),
        ):
            if args.only and draw.__name__ not in args.only:
                continue
            with plt.rc_context({"pdf.use14corefonts": draw is contention}):
                fig = draw()
                fig.savefig(args.output / (name + ".pdf"), metadata={"CreationDate": None})
                plt.close(fig)


if __name__ == "__main__":
    main()
