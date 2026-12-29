"""Shared timing checks and plotting routines for the journal figures."""

import hashlib
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

CATEGORIES = Path(__file__).resolve().parents[1] / "data" / "experiments"
MOTIVATION = CATEGORIES / "01-motivation"
SCALING = CATEGORIES / "02-scheduler-convergence" / "results"
MECHANISMS = CATEGORIES / "03-mechanism-ablation"
NATIVE = MECHANISMS / "evidence" / "native-kernels"


def result_table(directory, name, legacy_sha256):
    """Resolve a renamed table in either data edition."""
    path = directory / name
    if not path.exists():
        for candidate in directory.glob("*" + path.suffix):
            if hashlib.sha256(candidate.read_bytes()).hexdigest() == legacy_sha256:
                return candidate
    return path


SOURCES = {
    "horizontal": result_table(
        MECHANISMS / "results", "HBM2-four-way-timing.json",
        "9714dedd8e350dd0511f3f3ffeef83dce0b6b6687a415d49e6881105da9a52b5",
    ),
    "convergence": result_table(
        SCALING, "convergence-504-AS-AV-endpoints.csv",
        "bd69ac6052cad916eecf28242b6b1c97c7fa075174053de11caed3244fa6dc4f",
    ),
    "ingress": MECHANISMS / "evidence" / "atu-ingress-and-return" / "boundary-sensitivity.json",
    "light_load": result_table(
        MECHANISMS / "results", "B-paired-idle-and-4-peers.csv",
        "c59879de4cd6fabed14966d9d10eda943e54d8da50eff28a0a8c5247e20de3bd",
    ),
    "heavy_load": result_table(
        MECHANISMS / "results", "B-paired-16-peers.csv",
        "46a1ff45aaf6916c751642996b43556d66c9cbd2a3c1aec02329c1ec16d7e2fb",
    ),
    "remap": NATIVE / "verified-joint-prefix.json",
    "k_service": NATIVE / "c-direct-service-metrics.json",
    "k_fixed": NATIVE / "without-remapping" / "key-bank-events.csv",
    "k_remap": NATIVE / "full" / "key-bank-events.csv",
}

TICKS_PER_MS = 1.2e9


def indexed(rows, *fields):
    result = {}
    for row in rows:
        key = row[fields[0]] if len(fields) == 1 else tuple(row[name] for name in fields)
        if key in result:
            raise ValueError(f"Duplicate input for {fields} = {key}")
        result[key] = row
    return result


def link_pairs(data):
    light = indexed(data["light_load"], "arm")
    heavy = indexed(data["heavy_load"], "arm")
    return [(0, 32, light["fixed-idle"], light["feedback-idle"]),
            (4, 32, light["fixed-loaded"], light["feedback-loaded"]),
            (16, 16, heavy["fixed-loaded"], heavy["feedback-loaded"])]


def reduction(baseline, method):
    return 100 * (1 - float(method) / float(baseline))


def k_remap_pairs(data):
    arms = data["remap"]["arms"]
    commit = arms["full"]["c_validation"]["commit_after_step"] + 1
    peaks = []
    for key in ("k_fixed", "k_remap"):
        rows = [r for r in data[key] if r["phase"] == "foreground_k" and int(r["step"]) >= commit]
        if len(rows) != 144:
            raise ValueError("K-write comparison needs all 144 post-publish calls in both arms")
        peaks.append(max(int(r["peak_channel"]) for r in rows))
    service = data["k_service"]["K"]
    p99 = [service[key]["post_commit"]["device"]["p99_us"] for key in ("fixed", "remap")]
    step = [arms[key]["max_step_us"] for key in ("no_c", "full")]
    return commit, (peaks, p99, step)


def convergence_groups(data):
    rows = data["convergence"]
    factors = sorted({float(r["lambda_value"]) for r in rows})
    index = indexed(rows, "lambda_value", "batch", "context", "operator")
    if len(factors) != 21 or len(index) != 504:
        raise ValueError("The convergence sweep requires 21 factors and 504 endpoints")
    return {factor: [r for r in rows if float(r["lambda_value"]) == factor] for factor in factors}


def horizontal_rows(data):
    study = data["horizontal"]
    rows = indexed(study["rows"], "key")
    if (study["status"] != "passed" or study["hardware"]["platform"] != "HBM2-PIM"
            or not study["same_gpu_time"] or study["tick_hz"] != TICKS_PER_MS * 1000):
        raise ValueError("The horizontal ledger must pass the common HBM2-PIM audit")
    order = ("gpu-only", "paise", "attacc", "111")
    base = rows["gpu-only"]
    for key in order:
        row = rows[key]
        if (sum(row["steps"]) != row["decode_ticks"]
                or row["prefill_ticks"] + row["prep_ticks"] + row["decode_ticks"] != row["total_ticks"]
                or row["prefill_ticks"] != base["prefill_ticks"]):
            raise ValueError(f"Timing ledger does not close for {key}")
        if len(row["steps"]) != study["condition"]["output_length"]:
            raise ValueError("Unequal decode work in the horizontal comparison")
        if key != "gpu-only" and row["pim"] != "HBM2-PIM":
            raise ValueError(f"Non-matching PIM hardware in {key}")
    return [rows[key] for key in order]


BLACK, WHITE, GRAY, RED, DARK_RED = "#000000", "#ffffff", "#a6a6a6", "#d62828", "#8b0000"


NEUTRALS = ((WHITE, "///"), (GRAY, "xx"), ("#606060", ".."))


PROPOSED = (RED, "\\\\")


METHOD_COLORS = ((WHITE, "///"), (GRAY, "xx"), ("#737373", ".."), PROPOSED)


WIDTH = 7.10

def panel(ax, label, title, ylabel=None):
    ax.set_title(f"({label}) {title}", pad=5)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", zorder=0)


def columns(height=2.56):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, height))
    fig.subplots_adjust(left=0.091, right=0.984, bottom=0.22, top=0.88, wspace=0.31)
    return fig, axes


def legend(obj, *args, **kwargs):
    obj.legend(*args, **kwargs).get_frame().set_linewidth(0.55)


def swatches(styles, labels):
    return [Patch(facecolor=c, hatch=h, edgecolor=BLACK, linewidth=0.55, label=title)
            for (c, h), title in zip(styles, labels, strict=True)]


def bars(ax, x, values, style, width=0.28, bottom=None):
    color, hatch = style
    return ax.bar(x, values, width=width, bottom=bottom, color=color, hatch=hatch,
                  edgecolor=BLACK, linewidth=0.55, zorder=2)


def tick_line(ax, y):
    ax.axhline(y, color=BLACK, linestyle="--", linewidth=0.7, zorder=1)


def label_bars(ax, rectangles, fmt, offset=3, x_offset=0):
    for rect in rectangles:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        ax.annotate(format(h, fmt), (rect.get_x() + rect.get_width()/2, rect.get_y() + h),
                    xytext=(x_offset, offset if h >= 0 else -offset), textcoords="offset points",
                    ha="center", va=va, fontsize=7.4)


def mechanism_breakdown(data):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.17))
    fig.subplots_adjust(left=0.085, right=0.979, bottom=0.145, top=0.835, hspace=0.82, wspace=0.34)
    fig.text(0.529, 0.987, "(a) ATU ingress and query timing", ha="center", va="top", fontsize=9.5, weight="bold")
    atu = (NEUTRALS[0], PROPOSED, NEUTRALS[1])
    legend(fig, handles=swatches(atu, ("Direct", "SRAM-ATU", "PAISE-DLA")),
           ncol=3, loc="upper center", bbox_to_anchor=(0.529, 0.947))
    timings = indexed(data["ingress"], "scope", "context")
    for ax, (scope, title, ymax) in zip(axes[0], (
        ("last_ingress_ready", "Last ingress word ready", 4.8),
        ("query_to_result_link", "Query to returned result", 1.43),
    ), strict=True):
        ax.set_title(title, pad=4)
        ax.grid(axis="y")
        ax.set_ylabel("Latency / Direct")
        for i, (key, style) in enumerate(zip(("direct", "atu_norm", "dla_norm"), atu, strict=True)):
            values = [timings[scope, s].get(key, 1.0) for s in (128, 256, 512)]
            label_bars(ax, bars(ax, np.arange(3)+0.24*(i-1), values, style, width=0.22), ".2f", 2)
        ax.set_ylim(0, ymax)
        ax.set_xticks(range(3), ["128", "256", "512"])
        ax.set_xlabel("Context length")

    b, c = axes[1]
    panel(b, "b", "Feedback under link contention", "Decode reduction (%)")
    load = link_pairs(data)
    values = [reduction(off["decode_ms"], on["decode_ms"]) for _, _, off, on in load]
    rects = bars(b, np.arange(3), values, PROPOSED, width=0.50)
    tick_labels = []
    for rect, (streams, steps, _, row) in zip(rects, load, strict=True):
        first_gpu = f'step {row["first_gpu_step"]}' if row["first_gpu_step"] else "no switch"
        tick_labels.append(f"{streams} streams\nR{steps}, {first_gpu}")
        height = rect.get_height()
        x = rect.get_x() + rect.get_width()/2
        b.text(x, max(height, 0.0)+0.36, f"{height:+.3f}%", ha="center", fontsize=7.6)
    tick_line(b, 0)
    b.set_ylim(-1.0, 14)
    b.set_xticks(range(3), tick_labels)
    b.set_xlabel("Competing traffic")

    commit, pairs = k_remap_pairs(data)
    panel(c, "c", f"K remapping (published at step {commit})", "Reduction vs. fixed (%)")
    rects = bars(c, np.arange(3), [reduction(*pair) for pair in pairs], PROPOSED, width=0.50)
    label_bars(c, rects, ".2f", 2)
    c.set_ylim(0, 58)
    c.set_xticks(range(3), ["Peak writes\nper channel", "K-write\nservice P99", "Maximum\nfull step"])
    return fig


def convergence(data):
    fig, (a, b) = columns()
    panel(a, "a", "Confirmed updates", "Updates")
    groups = convergence_groups(data)
    lambdas = list(groups)
    actual = [[int(r["actual_confirmed_update"]) for r in group] for group in groups.values()]
    centers = [median(values) for values in actual]
    lo = [c-min(values) for c, values in zip(centers, actual, strict=True)]
    hi = [max(values)-c for c, values in zip(centers, actual, strict=True)]
    theoretical = []
    for group in groups.values():
        if len(unique := {int(r["ideal_confirmed_update"]) for r in group}) != 1:
            raise ValueError("Different constant-target predictions at one smoothing factor")
        theoretical.append(unique.pop())
    a.plot(lambdas, theoretical, "--", color=BLACK, linewidth=0.95, label="Constant-target model", zorder=2)
    a.errorbar(lambdas, centers, yerr=(lo, hi), fmt="o", ms=3.0, mfc=WHITE, mec=DARK_RED,
               color=DARK_RED, capsize=2, linewidth=0.85, label="Observed min–max", zorder=3)
    a.axvline(0.8, color="#777777", linestyle=":", linewidth=0.7)
    a.annotate("28 updates", (0.8, 28), xytext=(9,-9), textcoords="offset points", va="top")
    a.set(xlabel="EMA smoothing factor λ", xlim=(0.693, 0.907), ylim=(16, 56),
          xticks=(0.70, 0.75, 0.80, 0.85, 0.90))
    legend(a, loc="upper left")

    panel(b, "b", "Time to confirm, λ = 0.80", "Simulation time (ms)")
    fixed = indexed(groups[0.8], "batch", "context", "operator")
    batch = ("4", "8", "16", "32")
    styles = (NEUTRALS[0], NEUTRALS[1], PROPOSED)
    context = ("128", "512", "1024")
    for i, (c, style) in enumerate(zip(context, styles, strict=True)):
        values = []
        for n in batch:
            a_time = fixed[n, c, "AS"]["actual_elapsed_ms"]
            if a_time != fixed[n, c, "AV"]["actual_elapsed_ms"]:
                raise ValueError("AS and AV confirmation times no longer match")
            values.append(float(a_time))
        bars(b, np.arange(4)+0.23*(i-1), values, style, width=0.21)
    b.set_xticks(range(4), batch)
    b.set(xlabel="Batch size", ylim=(0, 6.4))
    legend(b, handles=swatches(styles, tuple(f"C{c}" for c in context)), ncol=3, loc="upper left")
    return fig
