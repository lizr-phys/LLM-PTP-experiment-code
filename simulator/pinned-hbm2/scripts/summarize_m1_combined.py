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
PARTS = (("standalone_layout_ms", "独立布局准备（输入＋索引）"),
         ("fused_output_ms", "融合输出归约与整理"),
         ("fused_masked_update_ms", "融合掩码合并"))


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
    font = next((x for x in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei")
                 if x in names), None)
    require(font is not None, "Existing CJK font required; no dependency is installed by this script")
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
    ax.set(xlabel="初始上下文 S（token）", ylabel="batch B",
           zlabel="GPU有效带宽（GB/s）", xlim=(100, 570), ylim=(.6, 8.6), zlim=(225, 560))
    ax.set_xticks([128, 512]); ax.set_yticks([1, 2, 4, 8]); ax.set_zticks([256, 512])
    ax.set_box_aspect((1.55, 1.65, 1.05))
    ax.view_init(elev=24, azim=-58)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 1))
        axis._axinfo["grid"]["color"] = "#dddddd"
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65, pad=.14, fraction=.035)
    cb.set_label("广义适配 / 整批decode（%）")
    legend = [Line2D([], [], color="#444444", marker=m, ls="", markersize=7, label=lab)
              for m, lab in (("D", "A：两版共用基准"), ("o", "S、W：V1对照"), ("^", "B2、B4、B8：本轮"))]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.48, .10), ncol=3, frameon=False)
    fig.suptitle("V1＋本轮 M1：上下文、batch、带宽的已测参数点", y=.96, fontsize=13)
    fig.text(.5, .045, "GPT-2 / 输出4 / seed7 / KV预留1024 / 固定AS+AV；仅6组仿真参数点，不作曲面插值。", ha="center", fontsize=9)
    fig.text(.5, .008, "颜色为广义适配占比，包含独立布局准备及融合归约、掩码合并；不能全部视作纯重排。", ha="center", fontsize=8)
    save(fig, "m1-combined-3d")

    groups = [(["A", "B2", "B4", "B8"], "batch B", "S128，GPU 512 GB/s",
               lambda r: r["batch"]),
              (["A", "S"], "初始上下文 S（token）", "B1，GPU 512 GB/s",
               lambda r: r["input_length"]),
              (["W", "A"], "GPU有效带宽（GB/s）", "S128，B1",
               lambda r: r["bandwidth_GBs"])]
    fig, axes = plt.subplots(3, 3, figsize=(10.8, 8.5), sharey="row",
                             gridspec_kw={"width_ratios": [1.6, 1, 1]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.17, top=.86, hspace=.52, wspace=.18)
    mode_names = {"gpu_only": "GPU-only", "paise": "固定AS+AV"}
    for col, (ids, xlabel, fixed, get_x) in enumerate(groups):
        x = np.arange(len(ids)); rs = [paise[k] for k in ids]
        ax = axes[0, col]
        for j, mode in enumerate(("gpu_only", "paise")):
            vals = [next(r["decode_ms"] for r in rows if r["setting"] == k and r["mode"] == mode) for k in ids]
            bars = ax.bar(x + (j-.5)*.36, vals, width=.36,
                          color=("#777777", "#3776AB")[j], label=mode_names[mode])
            ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_title(f'{chr(97+col)}  {xlabel}\n固定：{fixed}', fontsize=10)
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
    axes[0, 0].set_ylabel("整批4步decode（ms）")
    axes[1, 0].set_ylabel("适配相关kernel合计（ms）")
    axes[2, 0].set_ylabel("占本组PAISE decode（%）")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, .93), ncol=2, frameon=False, fontsize=9)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .078), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("V1＋本轮 M1：三个单变量对照（GPT-2 / 输出4 / seed7 / KV1024）", y=.985, fontsize=12)
    fig.text(.5, .04, "三列各保留其固定条件；共同基准A在各列重复展示，实际共6组参数。带宽仅改变GPU服务上限，GPU↔PIM始终512 GB/s。", ha="center", fontsize=8)
    fig.text(.5, .012, "蓝色仅为独立布局准备；红黄包含融合算术。整批decode不含prefill/初始化，PAISE减GPU-only不代表DLA。", ha="center", fontsize=8)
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
    chinese = [{"点": r["setting"], "来源": r["origin"], "上下文token": r["input_length"],
                "batch": r["batch"], "GPU带宽GB每秒": r["bandwidth_GBs"],
                "GPU到PIM带宽GB每秒": r["gpu_pim_bandwidth_GBs"],
                "模式": "GPU-only" if r["mode"] == "gpu_only" else "固定AS+AV",
                "整批4步ms": r["decode_ms"], "平均每步ms": r["mean_step_ms"],
                "摊销每token_ms": r["amortized_output_token_ms"],
                "吞吐token每秒": r["throughput_tokens_s"],
                "蓝色独立布局_ms": r["standalone_layout_ms"],
                "红色融合输出_ms": r["fused_output_ms"],
                "黄色融合合并_ms": r["fused_masked_update_ms"],
                "广义适配_ms": r["broad_gpu_adaptation_ms"],
                "广义适配占比_百分数": 100*r["broad_gpu_adaptation_fraction"],
                "独立布局占比_百分数": 100*r["standalone_layout_fraction"],
                "原始运行": r["source_run"]} for r in rows]
    write_csv(out / "M1-两版汇总.csv", chinese)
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
    lines = ["# V1与batch版M1汇总", "", "共6组不同参数，每组GPU-only与固定AS+AV；A为两版同一原始运行。无新仿真。", "",
             "| 点 | S | B | GPU GB/s | GPU-only ms | PAISE ms | 广义适配 ms | 广义适配 % | 独立布局 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["mode"] != "paise":
            continue
        g = next(x for x in rows if x["setting"] == r["setting"] and x["mode"] == "gpu_only")
        lines.append(f'| {r["setting"]} | {r["input_length"]} | {r["batch"]} | {r["bandwidth_GBs"]} | {g["decode_ms"]:.6f} | {r["decode_ms"]:.6f} | {r["broad_gpu_adaptation_ms"]:.5f} | {100*r["broad_gpu_adaptation_fraction"]:.2f} | {100*r["standalone_layout_fraction"]:.2f} |')
    lines += ["", "三维轴：S、B、GPU有效带宽；颜色是广义适配占比，不是曲面。虚线只标记已测单变量对照。",
              "二维图：三列分别改变B、S、带宽；三行分别为整批时间、三色绝对时间、三色占比。",
              "GPU↔PIM带宽始终512 GB/s。S为初始上下文，4步为S到S+3；KV预留1024不变。",
              "蓝色仅为独立布局准备，红黄含融合工作。PAISE减GPU-only不是DLA；无Ideal/M2/M3新结果。",
              "单seed确定性仿真与资源模型，无物理GPU测量，无重复统计，不推断参数交互。",
              "", "原图位置（哈希见summary.json）：", *["- " + p for p in preserved]]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("M1_COMBINED_COMPLETE", out)
    print("SETTINGS", 6, "MODE_ROWS", len(rows), "NEW_SIMULATIONS", 0)


if __name__ == "__main__":
    main()
