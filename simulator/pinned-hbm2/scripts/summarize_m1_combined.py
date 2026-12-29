#!/usr/bin/env python3
"""Merge existing M1 observations; no simulator, capture or new parameter sweep."""
import argparse
import copy
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.motivation import read_json as read, dump_json as dump, sha, write_csv, m1_measure

METRICS = ("decode_ms", "broad_gpu_adaptation_ms", "standalone_layout_ms",
           "broad_gpu_adaptation_fraction", "standalone_layout_fraction",
           "fused_output_ms", "fused_masked_update_ms")
COLORS = ("#4477AA", "#EE6677", "#CCBB44")
PARTS = (("standalone_layout_ms", "Layout preparation (input + index)"),
         ("fused_output_ms", "Fused reduction and layout"),
         ("fused_masked_update_ms", "Fused masked merge"))


def local(path):
    p = (ROOT / path).resolve()
    p.relative_to(ROOT)
    return p


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(cfg):
    v1 = read(local(cfg["v1_report"]))
    study = read(local(cfg["batch_study"]) / "study.json")
    batch_summary = read(local(cfg["batch_study"]) / "analysis/summary.json")
    require(study["status"] == "complete", "Batch campaign is incomplete")
    baseline = v1["source_cases"][cfg["baseline_case"]]
    require(all(Path(baseline[m]).resolve() == Path(study["cases"]["1"][m]).resolve()
                for m in ("gpu_only", "paise")), "Shared baseline is not the same run")
    preserved = [local(p) for p in cfg["preserved_figures"]]
    preserved_hashes = {str(p): sha(p) for p in preserved}
    source_files = {local(cfg["v1_report"]),
                    local(cfg["batch_study"]) / "study.json",
                    local(cfg["batch_study"]) / "analysis/summary.json"}
    rows, proofs = [], []
    common = None
    for setting in cfg["settings"]:
        case = (v1["source_cases"][setting["case"]] if setting["source"] == "v1"
                else study["cases"][str(setting["batch"])])
        comparison_path = local(case["comparison"])
        comparison = read(comparison_path)
        reference_path = local(case["reference"])
        source_files.update((comparison_path, reference_path))
        require(comparison["passed"] and comparison["pim_reference"]["passed"]
                and read(reference_path)["status"] == "matched", "Historical numerical gate failed")
        require(sha(reference_path) == comparison["pim_reference"]["sha256"],
                "Historical FP16 reference has changed")
        proofs.append(dict(setting=setting["id"], comparison=str(comparison_path),
                           numerical_reused=True, numerical_rerun=False))
        for mode in ("gpu_only", "paise"):
            run = local(case[mode])
            require(Path(comparison["paths"][mode]).resolve() == run, "Comparison/source mismatch")
            source_files.update(run / name for name in ("config.json", "result.json", "operators.csv"))
            config = read(run / "config.json")
            args, hw = config["arguments"], config["hardware"]
            require((args["input_length"], args["batch_size"], hw["gpu"]["memory_bandwidth_GBs"])
                    == (setting["context"], setting["batch"], setting["bandwidth_GBs"]),
                    "Coordinates differ from raw config")
            require(args["output_length"] == cfg["controls"]["output_length"]
                    and args["seed"] == cfg["controls"]["seed"]
                    and args["pim_kv_capacity"] == cfg["controls"]["pim_kv_capacity"]
                    and args["model"] == cfg["controls"]["model"]
                    and args["mode"] == mode, "Fixed controls differ")
            if mode == "paise":
                require(args["offload_policy"] == "as_av", "Unexpected placement policy")
            # Compare real model/weights and timing resources; bandwidth is the one allowed HW variation.
            gpu_fixed = copy.deepcopy(hw["gpu"])
            gpu_fixed.pop("memory_bandwidth_GBs")
            signature = dict(gpu=gpu_fixed, pim=hw["pim"], trace=hw["gpu_trace"],
                             tick_hz=hw["tick_hz"], model=config["model_sha256"],
                             weights=config["weights"]["sha256"], data_kind=config["data_kind"])
            if common is None:
                common = signature
            require(signature == common, "Timing/model/precision resources differ")
            row, steps, _ = m1_measure(run)
            require(len(steps) == cfg["controls"]["output_length"], "Unexpected decode step count")
            require(math.isclose(row["decode_ms"], 1000*comparison["seconds"][mode], abs_tol=1e-12), "Comparison timing differs from raw events")
            cached = (next(r for r in read(local(case["m1"]) / "summary.json")["cases"]
                           if r["source_run"] == str(run)) if setting["source"] == "v1" and mode == "paise"
                      else next((r for r in batch_summary["rows"] if r["source_run"] == str(run)), None))
            if cached is not None:
                require(all(math.isclose(row[k], cached[k], rel_tol=1e-12, abs_tol=1e-12)
                            for k in METRICS), "Raw events differ from historical summary")
                require(row["result_sha256"] == cached["result_sha256"]
                        and row["operators_sha256"] == cached["operators_sha256"],
                        "Raw source hash differs from historical summary")
            require(math.isclose(row["broad_gpu_adaptation_ms"],
                                sum(row[k] for k, _ in PARTS), abs_tol=1e-12),
                    "Adaptation categories do not sum")
            row.update(setting=setting["id"], origin=setting["origin"],
                       bandwidth_GBs=setting["bandwidth_GBs"],
                       gpu_pim_bandwidth_GBs=hw["gpu"]["gpu_pim_bandwidth_GBs"],
                       mean_step_ms=row["decode_ms"] / row["output_length"],
                       amortized_output_token_ms=row["decode_ms"] / (row["output_length"] * row["batch"]),
                       throughput_tokens_s=1000 * row["batch"] * row["output_length"] / row["decode_ms"])
            rows.append(row)
    coordinates = {(r["input_length"], r["batch"], r["bandwidth_GBs"]) for r in rows}
    require(len(rows) == 12 and len(coordinates) == 6, "Expected six unique settings and two modes")
    return rows, proofs, common, source_files, preserved_hashes


def figures(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, colors, cm
    from matplotlib.lines import Line2D
    import numpy as np

    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((x for x in ("DejaVu Sans", "Liberation Sans", "Arial")
                 if x in names), None)
    require(font is not None, "A sans-serif font is required")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [font, "DejaVu Sans"],
                         "font.size": 9, "axes.unicode_minus": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    def save(fig, name):
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(out / (name + "." + suffix), dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    paise = {r["setting"]: r for r in rows if r["mode"] == "paise"}
    fig = plt.figure(figsize=(10.6, 6.0))
    ax = fig.add_subplot(111, projection="3d", proj_type="ortho")
    fig.subplots_adjust(left=.03, right=.79, bottom=.20, top=.88)
    # Dotted segments join measured one-variable contrasts only; they are not a fitted surface.
    for ids in (("A", "B2", "B4", "B8"), ("A", "S"), ("W", "A")):
        rs = [paise[k] for k in ids]
        ax.plot([r["input_length"] for r in rs], [r["batch"] for r in rs],
                [r["bandwidth_GBs"] for r in rs], color="#aaaaaa", ls=":", lw=1.1)
    norm = colors.Normalize(vmin=0, vmax=30)
    cmap = plt.get_cmap("viridis")
    for key, r in paise.items():
        marker = "D" if key == "A" else ("o" if key in ("S", "W") else "^")
        x, y, z = r["input_length"], r["batch"], r["bandwidth_GBs"]
        ax.scatter(x, y, z, s=85, marker=marker,
                   color=cmap(norm(100 * r["broad_gpu_adaptation_fraction"])),
                   edgecolors="#222222", linewidths=.7, depthshade=False)
        ax.text(x + 10, y + .06, z + {"A": -45, "B2": 35}.get(key, 10),
                f'{key}  {100*r["broad_gpu_adaptation_fraction"]:.2f}%', fontsize=9, ha="right" if key == "B2" else "left")
    ax.set(xlabel="Initial context S (tokens)", ylabel="batch B",
           zlabel="GPU bandwidth (GB/s)", xlim=(100, 570), ylim=(.6, 8.6), zlim=(225, 560))
    ax.set_xticks([128, 512]); ax.set_yticks([1, 2, 4, 8]); ax.set_zticks([256, 512])
    ax.set_box_aspect((1.55, 1.65, 1.05))
    ax.view_init(elev=24, azim=-58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 1))
        axis._axinfo["grid"]["color"] = "#dddddd"
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65, pad=.14, fraction=.035)
    cb.set_label("Adaptation / batch decode (%)")
    legend = [Line2D([], [], color="#444444", marker=m, ls="", markersize=7, label=lab)
              for m, lab in (("D", "A shared baseline"), ("o", "S and W from V1"), ("^", "B2, B4 and B8"))]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.48, .10), ncol=3, frameon=False)
    fig.suptitle("M1 observations by context, batch and bandwidth", y=.96, fontsize=13)
    fig.text(.5, .045, "GPT-2, four outputs, seed 7, KV capacity 1024 and fixed AS+AV. Six measured settings without interpolation.", ha="center", fontsize=9)
    fig.text(.5, .008, "Color indicates the combined share of layout preparation, fused reduction and masked merge, including arithmetic.", ha="center", fontsize=8)
    save(fig, "m1-combined-3d")

    groups = [(["A", "B2", "B4", "B8"], "batch B", "S128, GPU 512 GB/s",
               lambda r: r["batch"]),
              (["A", "S"], "Initial context S (tokens)", "B1, GPU 512 GB/s",
               lambda r: r["input_length"]),
              (["W", "A"], "GPU bandwidth (GB/s)", "S128, B1",
               lambda r: r["bandwidth_GBs"])]
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.5), sharey="row",
                             gridspec_kw={"width_ratios": [1.6, 1, 1]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.17, top=.86, hspace=.52, wspace=.18)
    mode_names = {"gpu_only": "GPU-only", "paise": "Fixed AS+AV"}
    for col, (ids, xlabel, fixed, get_x) in enumerate(groups):
        x = np.arange(len(ids)); rs = [paise[k] for k in ids]
        ax = axes[0, col]
        for j, mode in enumerate(("gpu_only", "paise")):
            vals = [next(r["decode_ms"] for r in rows if r["setting"] == k and r["mode"] == mode) for k in ids]
            bars = ax.bar(x + (j-.5)*.36, vals, width=.36,
                          color=("#777777", "#3776AB")[j], label=mode_names[mode])
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_title(f'{chr(97+col)}  {xlabel}\nFixed at {fixed}', fontsize=10)
        ax.set_ylim(0, 5.5)
        for rowindex, percent in ((1, False), (2, True)):
            ax = axes[rowindex, col]; bottom = np.zeros(len(rs))
            for (key, label), color in zip(PARTS, COLORS):
                vals = np.array([r[key] * 100 / r["decode_ms"] if percent else r[key] for r in rs])
                ax.bar(x, vals, bottom=bottom, color=color, width=.60, label=label)
                bottom += vals
            for i, v in enumerate(bottom):
                ax.text(x[i], v + (0.7 if percent else .025),
                        f"{v:.2f}%" if percent else f"{v:.4f}", ha="center", fontsize=8)
            ax.set_ylim(0, 30 if percent else 1.12)
        for i in range(3):
            ax = axes[i, col]
            ax.set_xticks(x, [str(get_x(r)) for r in rs])
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True); ax.grid(axis="y", color="#eeeeee", linewidth=.6)
        axes[2, col].set_xlabel(xlabel)
    axes[0, 0].set_ylabel("Batch decode time (ms)")
    axes[1, 0].set_ylabel("Adaptation kernels (ms)")
    axes[2, 0].set_ylabel("PAISE decoding time (%)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .93), ncol=2, frameon=False, fontsize=9)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .078), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("M1 single-factor comparisons (GPT-2 / O4 / seed 7 / KV1024)", y=.985, fontsize=12)
    fig.text(.5, .04, "The three panels share baseline A across six settings. Only GPU bandwidth changes in the bandwidth sweep. The link stays at 512 GB/s.", ha="center", fontsize=8)
    fig.text(.5, .012, "Blue represents layout preparation. Red and yellow include arithmetic. Decoding excludes prefill and initialization. The PAISE–GPU gap includes costs beyond DLA.", ha="center", fontsize=8)
    save(fig, "m1-combined-controls")
    return font


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/m1_combined_figures_20261022.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    require(sys.platform == "linux", "Execute analysis on Ubuntu")
    config_path = local(args.config)
    cfg = read(config_path)
    out = local(args.output_dir)
    require(not out.exists(), "Use a new output directory; historical records are preserved")
    rows, proofs, common, sources, preserved = collect(cfg)
    out.mkdir(parents=True)
    dump(out / "figure-contract.json", cfg["figure_contract"])
    write_csv(out / "summary.csv", rows)
    summary_rows = [{"point": r["setting"], "source": r["origin"], "context_tokens": r["input_length"],
                "batch": r["batch"], "gpu_bandwidth_GBs": r["bandwidth_GBs"],
                "gpu_pim_bandwidth_GBs": r["gpu_pim_bandwidth_GBs"],
                "mode": "GPU-only" if r["mode"] == "gpu_only" else "Fixed AS+AV",
                "batch_decode_4_steps_ms": r["decode_ms"], "mean_step_ms": r["mean_step_ms"],
                "amortized_ms_per_token": r["amortized_output_token_ms"],
                "throughput_tokens_per_s": r["throughput_tokens_s"],
                "layout_preparation_ms": r["standalone_layout_ms"],
                "fused_reduction_layout_ms": r["fused_output_ms"],
                "fused_masked_merge_ms": r["fused_masked_update_ms"],
                "total_layout_adaptation_ms": r["broad_gpu_adaptation_ms"],
                "total_layout_adaptation_percent": 100*r["broad_gpu_adaptation_fraction"],
                "layout_preparation_percent": 100*r["standalone_layout_fraction"],
                "source_run": r["source_run"]} for r in rows]
    write_csv(out / "M1-combined-summary.csv", summary_rows)
    font = figures(rows, out)
    require(all(sha(Path(p)) == digest for p, digest in preserved.items()), "Original figure changed")
    source_hashes = {str(p): sha(p) for p in sorted(sources)}
    dump(out / "summary.json", dict(status="complete", no_new_simulations=True,
         unique_settings=6, mode_rows=12, rows=rows, historical_numerical_evidence=proofs,
         controls=cfg["controls"], common_resources=common, font=font,
         source_files_sha256=source_hashes, preserved_figures_sha256=preserved,
         script_sha256=sha(Path(__file__)), config_sha256=sha(config_path),
         source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
         source_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()))
    lines = ["# M1 combined results", "", "Six settings compare GPU-only with fixed AS+AV. Both studies share the same baseline A. This report uses existing runs.", "",
             "| Point | S | B | GPU GB/s | GPU-only ms | PAISE ms | Adaptation ms | Adaptation % | Preparation % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["mode"] != "paise":
            continue
        g = next(x for x in rows if x["setting"] == r["setting"] and x["mode"] == "gpu_only")
        lines.append(f'| {r["setting"]} | {r["input_length"]} | {r["batch"]} | {r["bandwidth_GBs"]} | {g["decode_ms"]:.6f} | {r["decode_ms"]:.6f} | {r["broad_gpu_adaptation_ms"]:.5f} | {100*r["broad_gpu_adaptation_fraction"]:.2f} | {100*r["standalone_layout_fraction"]:.2f} |')
    lines += ["", "The axes show S, B and GPU bandwidth. Color represents the adaptation share. Dashed lines connect measured single-factor comparisons.",
              "The three columns vary B, S and bandwidth. Rows show batch time, category times and their shares.",
              "The GPU–PIM link stays at 512 GB/s. The four steps span S through S+3 with KV capacity 1024.",
              "Blue covers preparation and red and yellow include fused work. The PAISE–GPU gap covers other costs too. No new Ideal, M2 or M3 results appear.",
              "The deterministic single-seed sweep uses a resource model. It does not estimate parameter interactions or sampling uncertainty.",
              "", "Source figures and paths (see summary.json for digests)", *["- " + p for p in preserved]]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("M1_COMBINED_COMPLETE", out)
    print("SETTINGS", 6, "MODE_ROWS", len(rows), "NEW_SIMULATIONS", 0)


if __name__ == "__main__":
    main()
