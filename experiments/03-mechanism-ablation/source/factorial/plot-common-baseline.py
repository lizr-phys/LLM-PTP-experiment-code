"""Plot the verified native comparisons with one GPU-only denominator."""
import argparse
import csv
import json
from math import ceil, floor, isclose
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


SUPPORT = Path(__file__).resolve().parent
STEM = "LLM-PTP-common-GPU-only"
SIZE_MM = (185, 151)
CORAL = "#965139"
TEAL = "#086D78"
SLATE = "#405975"
INK = "#192D3C"
MUTED = "#516474"
RULE = "#DAE4EA"
PALE = "#E6F3F0"
PALE_BLUE = "#EDF3FA"

EXPECTED = ("gpu-only", "paise", "000", "100", "010", "001", "110", "101", "011", "111")
QUALIFICATION = {
    "LLM-PTP Full": ("Included", "The workload, GPU timing and HBM2-PIM configuration match."),
    "PAISE": ("Included as a local reconstruction", "The separate PAISE driver uses the same GPU configuration, prefill checkpoint and workload."),
    "AttAcc": ("Alignment pending", "The authors' GPT-2 simulator uses different default GPU timings and HBM3-PIM."),
    "STARC": ("Port pending", "The released code uses Mistral-7B and HBM3-PIM. The main workload requires GPT-2 clustering, cluster selection and cost data."),
    "PAPI": ("Port pending", "The common model needs the FC-PIM and Attn-PIM schedulers and both PIM resource types."),
    "DCC": ("Port pending", "The compiler-generated operators, layouts and backend need a common end-to-end measurement path."),
    "HELIX": ("Port pending", "The comparison requires shared GPU operator timings, the same DRAM-PIM backend and valid workload partitions."),
    "ORCHES": ("Common workload pending", "The authors evaluate test-time reasoning branches. Match the amount of useful work generated."),
    "PLAIN": ("Port pending", "Match precision and the end-to-end measurement path. Check how quantization affects the task."),
    "CHIME": ("Port pending", "The comparison needs a DIMM-PIM and pipeline model under the shared GPU configuration."),
    "TokenStack": ("Port pending", "The platform needs tiered HBM stacks, cache scheduling and mixed-precision execution."),
    "NeuPIMs": ("Port pending", "The authors use an NPU. Verify the execution model under matched conditions."),
    "PATTON": ("Port pending", "The GDDR6 AiM and vLLM results cover attention and runtime-triggered prefill recomputation."),
    "DOPS": ("Port pending", "Align the Ascend NPU and GDDR6 AiM setup with the common GPU/PIM hardware and the full frontend and backend."),
    "Quest": ("Port pending", "Validate access patterns, timing and generation quality on GPT-2 with the released sparse GPU kernels."),
    "SparQ": ("Port pending", "The released sparse GPU approach needs validation with full GPT-2 generation on the common GPU path."),
}


def shade(fig, y0, y1, fill):
    fig.add_artist(Rectangle((0.041, y0), 0.924, y1-y0, transform=fig.transFigure,
                             color=fill, linewidth=0, zorder=-1))


def render(data, output):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": RULE, "xtick.color": MUTED, "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.facecolor": "white",
    })
    rows = data["rows"]
    gpu = rows[0]
    fig = plt.figure(figsize=tuple(n/25.4 for n in SIZE_MM), dpi=150)
    fig.text(0.043, 0.962, "Inference speedup on a shared GPU-only baseline", size=17.5, weight="bold", va="top")
    fig.text(0.045, 0.884, "GPT-2-small · FP16 weights · 12 layers · B8 · 768 input · 16 decode steps",
             fontsize=8.15, color=MUTED)
    fig.text(0.045, 0.848, f"Shared GPU-only time   {gpu['decode_ms']:.3f} ms decode   |   {gpu['total_ms']:.3f} ms total",
             fontsize=8.25, color=MUTED)
    bottom, top = 0.146, 0.787
    ax = fig.add_axes([0.441, bottom, 0.309, top-bottom])
    ax.patch.set_alpha(0)
    values = [row[k] for row in rows for k in ("decode_speedup", "total_speedup")]
    lo, hi = floor(min(values)*50)/50, ceil(max(values)*50)/50
    ax.set_xlim(lo-0.004, hi+0.002)
    ax.set_ylim(-0.5, len(rows)-0.5)
    ax.set_yticks([])
    ticks = [x/50 for x in range(round(lo*50), round(hi*50)+1)]
    ax.set_xticks(ticks, [f"{tick:.2f}×" for tick in ticks])
    ax.tick_params(axis="x", labelsize=7, length=2.4, pad=2)
    ax.grid(axis="x", color=RULE, linewidth=0.6)
    ax.axvline(1, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=2)
    switches = (0.278, 0.322, 0.366)
    fig.text(0.046, 0.800, "Method", fontsize=8.4, weight="bold")
    for x, label in zip(switches, "ABC"):
        fig.text(x, 0.800, label, ha="center", fontsize=8.4, weight="bold")
    look = [("decode", 0.852, "o", 0.146, TEAL), ("total", 0.954, "s", -0.146, SLATE)]
    for material, x, _marker, _offset, color in look:
        fig.text(x, 0.800, material.title(), ha="right", fontsize=8.3, weight="bold", color=color)
    height = (top-bottom)/len(rows)
    for i, row in enumerate(rows):
        y = len(rows)-1-i
        mid = bottom+(y+0.5)*height
        full = row["case"] == "111"
        if full or i == 0 or i % 2 == 0:
            shade(fig, mid-height/2, mid+height/2, PALE if full else PALE_BLUE if i == 0 else "#F6F9FB")
        fig.text(0.046, mid, row["name"], va="center", fontsize=8.6, weight="bold" if full else "normal")
        if row["switches"] is not None:
            for x, enabled in zip(switches, row["switches"]):
                fig.text(x, mid, "1" if enabled else "0", va="center", ha="center",
                         color=TEAL if enabled else MUTED, fontsize=8.5,
                         weight="bold" if enabled else "normal")
        for phase, x, marker, offset, color in look:
            value = row[phase+"_speedup"]
            rate_color = CORAL if value < 1 else color
            ax.plot(value, y+offset, marker=marker, ms=4.8, ls="none", color=rate_color,
                    mec="white", mew=0.45, zorder=3)
            fig.text(x, mid, f"{value:.3f}×", ha="right", va="center", color=rate_color,
                     fontsize=8.5, weight="bold" if full else "normal")
    fig.text(0.046, 0.067, "A  ATU     B  Online placement     C  Resident K remapping", size=7.6, color=MUTED)
    fig.text(0.046, 0.037, "Total includes prefill, initialization and decode. Values below 1× indicate a slowdown.",
             size=7.45, color=MUTED)
    if not data["complete"]:
        fig.text(0.70, 0.848, "VERIFIED ROWS TO DATE", color=CORAL, fontsize=7.6, weight="bold")
    fig.canvas.draw()
    for label in fig.findobj(mpl.text.Text):
        if label.get_visible() and label.get_text():
            box = label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            assert 0.01 < box.x0 < box.x1 < 0.992 and 0.01 < box.y0 < box.y1 < 0.992, label.get_text()
    for suffix, options in (("pdf", {"metadata": {"Title": "Inference speedup on a shared GPU-only baseline"}}),
                            ("svg", {}), ("png", {"dpi": 600})):
        fig.savefig(output/f"{STEM}.{suffix}", **options)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=SUPPORT/"verified-matrix.json")
    cli.add_argument("--papers", type=Path,
                     default=SUPPORT.parents[1]/"llmptp-gpu-only-20261124/support/comparison-data.json")
    cli.add_argument("--output", type=Path, default=SUPPORT.parent)
    cli.add_argument("--attacc-check", type=Path, default=SUPPORT/"ubuntu/attacc-baseline-check.json")
    cli.add_argument("--partial", action="store_true", help="Render only verified rows while the suite runs")
    args = cli.parse_args()
    result = json.loads(args.data.read_text(encoding="utf-8-sig"))
    assert result["complete"] or args.partial
    ids = tuple(row["case"] for row in result["rows"])
    assert ids == tuple(k for k in EXPECTED if k not in result["pending"])
    gpu = result["rows"][0]
    assert gpu["case"] == result["baseline"] == "gpu-only" and gpu["init_ticks"] == 0
    for row in result["rows"]:
        for phase in ("decode", "total"):
            assert isclose(row[f"{phase}_speedup"], gpu[f"{phase}_ticks"]/row[f"{phase}_ticks"], abs_tol=1e-12)
            assert isclose(row[f"{phase}_ms"], row[f"{phase}_ticks"]*1000/result["tick_hz"], abs_tol=1e-12)
    literature = json.loads(args.papers.read_text(encoding="utf-8-sig"))["literature"]
    chosen = QUALIFICATION.copy()
    if args.attacc_check.is_file():
        comparison = json.loads(args.attacc_check.read_text(encoding="utf-8-sig"))
        if not comparison["matches"]:
            adjusted = comparison["author_adjusted"]["decode_ms"]
            chosen["AttAcc"] = ("Alignment pending", f"With matched memory bandwidth, peak FP16 throughput and L2 capacity, the authors' GPU-only decoding time was "
                                          f"{adjusted:.3f} ms, compared with a local result of {gpu['decode_ms']:.3f} ms.")
    result["qualification"] = [
        {"work": paper["work"], "venue": paper["venue"], "platform": paper["platform"],
         "status": chosen[paper["work"]][0], "reason": chosen[paper["work"]][1],
         "paper": paper["url"], "repo": paper["repo"], "code": paper["code"]} for paper in literature
    ]
    folder = args.output/"support"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"timing.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=result["rows"][0].keys())
        writer.writeheader()
        writer.writerows(result["rows"])
    (folder/"presentation-data.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    render(result, args.output)
    print(f"{len(ids)} verified rows against one GPU-only record.")


if __name__ == "__main__":
    main()
