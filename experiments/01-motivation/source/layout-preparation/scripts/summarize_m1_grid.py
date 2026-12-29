#!/usr/bin/env python3
"""Audited 3 x 4 M1 grid: stacked cuboids for the three adaptation categories."""
import argparse, copy, datetime, math, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from paise.motivation import read_json as read, dump_json as dump, write_csv, sha, m1_measure
from run_m1_batch import inside
PARTS = (("standalone_layout_ms", "Layout preparation (input + index)", "#4477AA"),
         ("fused_output_ms", "Fused reduction and layout", "#EE6677"),
         ("fused_masked_update_ms", "Fused masked merge", "#CCBB44"))

def check(ok, message):
    if not ok: raise ValueError(message)

def export_steps(out, rows):
    step_rows = []
    for row in rows:
        _, steps, _ = m1_measure(inside(row["source_run"]))
        check(math.isclose(sum(s["total_ms"] for s in steps), row["decode_ms"], abs_tol=1e-12), "Step timing sum differs")
        for step in steps:
            ms = step["total_ms"]
            blue = step["input_layout_ms"] + step["kv_index_layout_ms"]
            red = step["fused_output_reduction_layout_ms"]; yellow = step["fused_masked_update_ms"]
            check(math.isclose((blue+red+yellow)/ms, step["broad_gpu_adaptation_fraction"], abs_tol=1e-12), "Step adaptation sum differs")
            step_rows.append(dict(condition=row["condition"], condition_label=row["condition_label"],
                initial_context=row["input_length"], bandwidth_GBs=row["bandwidth_GBs"], gpu_pim_bandwidth_GBs=row["gpu_pim_bandwidth_GBs"],
                batch=row["batch"], mode=row["mode"], step=step["token"], context_length=step["context_length"],
                total_ms=ms, amortized_output_token_ms=ms/row["batch"], throughput_tokens_s=1000*row["batch"]/ms,
                standalone_layout_ms=blue, fused_output_ms=red, fused_masked_update_ms=yellow,
                standalone_layout_percent=100*blue/ms, fused_output_percent=100*red/ms, fused_masked_update_percent=100*yellow/ms,
                broad_gpu_adaptation_percent=100*(blue+red+yellow)/ms, reused=row["reused"],
                gpu_tokens_equal=row["gpu_tokens_equal"], original_gpu_comparison_passed=row["original_gpu_comparison_passed"],
                pim_reference_bitwise_matched=True, source_run=row["source_run"]))
    check(len(step_rows)==96 and len({(x["condition"],x["batch"],x["mode"],x["step"]) for x in step_rows})==96, "Expected 96 unique step rows")
    write_csv(out/"steps.csv", step_rows)
    fields={"condition":"condition_id","condition_label":"condition","initial_context":"initial_context_tokens","bandwidth_GBs":"gpu_bandwidth_GBs",
        "gpu_pim_bandwidth_GBs":"gpu_pim_bandwidth_GBs","batch":"batch","mode":"mode","step":"step_index_0_based","context_length":"effective_context_tokens",
        "total_ms":"batch_step_ms","amortized_output_token_ms":"step_ms_per_output_token","throughput_tokens_s":"step_throughput_tokens_per_s",
        "standalone_layout_ms":"layout_preparation_ms","fused_output_ms":"fused_reduction_layout_ms","fused_masked_update_ms":"fused_masked_merge_ms",
        "standalone_layout_percent":"step_layout_preparation_percent","fused_output_percent":"step_fused_reduction_layout_percent","fused_masked_update_percent":"step_fused_masked_merge_percent",
        "broad_gpu_adaptation_percent":"step_total_layout_adaptation_percent","reused":"reused_configuration","gpu_tokens_equal":"gpu_tokens_equal",
        "original_gpu_comparison_passed":"original_gpu_comparison_passed","pim_reference_bitwise_matched":"pim_reference_bitwise_matched","source_run":"source_run"}
    write_csv(out/"M1-step-breakdown.csv", [{fields[k]:v for k,v in x.items()} for x in step_rows])
    return step_rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", required=True)
    p.add_argument("--output-dir")
    a = p.parse_args()
    check(sys.platform == "linux", "Execute on Ubuntu")
    study = inside(a.study_dir); state = read(study / "grid-study.json"); plan = read(study / "grid-plan.json")
    check(state["status"] == "complete", "The requested grid is incomplete; no values will be fabricated")
    cfg = plan["config"]; rows = []; proofs = []; signature = None
    for condition in cfg["conditions"]:
        child = inside(state["conditions"][condition["id"]]["study"])
        data = read(child / "study.json"); params = read(child / "plan.json")["config"]
        check(data["status"] == "complete", "Incomplete condition")
        for batch in cfg["batches"]:
            case = data["cases"][str(batch)]
            check(case["validated"], "Missing case validation")
            proof = read(inside(case["comparison"])); reference = inside(case["reference"])
            check(proof.get("usable_for_adaptation_plot", proof["passed"]) and proof["pim_reference"]["passed"]
                  and read(reference)["status"] == "matched", "Numerical evidence failed")
            check(sha(reference) == proof["pim_reference"]["sha256"], "FP16 reference hash changed")
            proofs.append(dict(condition=condition["id"], batch=batch, comparison=case["comparison"],
                               comparison_sha256=sha(inside(case["comparison"])), reference=str(reference),
                               reference_sha256=sha(reference), passed=proof["passed"], gpu_tokens_equal=proof.get("gpu_tokens_equal", True), reused=bool(condition.get("reuse") or case["reused"])))
            for mode in cfg["modes"]:
                run = inside(case[mode]); raw = read(run / "config.json")
                args = raw["arguments"]; hw = raw["hardware"]
                check((args["input_length"], args["batch_size"], hw["gpu"]["memory_bandwidth_GBs"])
                      == (condition["input_length"], batch, condition["bandwidth_GBs"]), "Coordinate mismatch")
                for name in ("model", "output_length", "seed", "pim_kv_capacity"):
                    check(args[name] == cfg["controls"][name], "Control differs: " + name)
                if mode == "paise": check(args["offload_policy"] == "as_av", "Fixed AS+AV required")
                fixed_gpu = copy.deepcopy(hw["gpu"]); fixed_gpu.pop("memory_bandwidth_GBs")
                fixed = dict(gpu=fixed_gpu, pim=hw["pim"], trace=hw["gpu_trace"], tick_hz=hw["tick_hz"],
                             model=raw["model_sha256"], weights=raw["weights"]["sha256"], precision=raw["data_kind"])
                if signature is None: signature = fixed
                check(fixed == signature, "Hardware/model/precision resources changed")
                row, steps, _ = m1_measure(run)
                check(len(steps) == 4 and row["mode"] == mode, "Unexpected decode mode/steps")
                check(math.isclose(row["decode_ms"], 1000*proof["seconds"][mode], abs_tol=1e-12), "Timing differs from comparison")
                for name, key in (("result.json", "result_sha256"), ("operators.csv", "operators_sha256")):
                    check(proof["artifacts_sha256"][str(run / name)] == row[key], "Raw artifact hash changed")
                check(math.isclose(sum(row[key] for key, _, _ in PARTS),
                                   row["broad_gpu_adaptation_ms"], abs_tol=1e-12), "Three parts do not sum")
                row.update(condition=condition["id"], condition_label=condition["label"],
                           bandwidth_GBs=condition["bandwidth_GBs"], reused=bool(condition.get("reuse") or case["reused"]),
                           mean_step_ms=row["decode_ms"]/4, amortized_output_token_ms=row["decode_ms"]/(4*batch),
                           throughput_tokens_s=1000*4*batch/row["decode_ms"],
                           gpu_pim_bandwidth_GBs=hw["gpu"]["gpu_pim_bandwidth_GBs"])
                row.update(gpu_tokens_equal=proof.get("gpu_tokens_equal", True), original_gpu_comparison_passed=proof["passed"], qualification=proof.get("qualification", "original_comparison_passed"))
                rows.append(row)
    check(len(rows) == 24 and len({(r["condition"], r["batch"]) for r in rows}) == 12, "Expected 12 complete pairs")
    out = inside(a.output_dir) if a.output_dir else study / "analysis"
    out.mkdir(parents=True, exist_ok=False)
    export_steps(out, rows)
    write_csv(out / "summary.csv", rows)
    display_rows = [{"condition": r["condition_label"], "initial_context_tokens": r["input_length"],
           "gpu_bandwidth_GBs": r["bandwidth_GBs"], "gpu_pim_bandwidth_GBs": r["gpu_pim_bandwidth_GBs"],
           "batch": r["batch"], "mode": "GPU-only" if r["mode"] == "gpu_only" else "Fixed AS+AV",
           "batch_decode_4_steps_ms": r["decode_ms"], "mean_step_ms": r["mean_step_ms"],
           "amortized_ms_per_output_token": r["amortized_output_token_ms"], "throughput_tokens_per_s": r["throughput_tokens_s"],
           "layout_preparation_ms": r["standalone_layout_ms"],
           "fused_reduction_layout_ms": r["fused_output_ms"], "fused_masked_merge_ms": r["fused_masked_update_ms"],
           "layout_preparation_percent": 100*r["standalone_layout_ms"]/r["decode_ms"],
           "fused_reduction_layout_percent": 100*r["fused_output_ms"]/r["decode_ms"],
           "fused_masked_merge_percent": 100*r["fused_masked_update_ms"]/r["decode_ms"],
           "total_layout_adaptation_ms": r["broad_gpu_adaptation_ms"], "total_layout_adaptation_percent": 100*r["broad_gpu_adaptation_fraction"],
           "reused_configuration": r["reused"], "gpu_tokens_equal": r["gpu_tokens_equal"], "original_gpu_comparison_passed": r["original_gpu_comparison_passed"], "pim_reference_bitwise_matched": True, "numerical_notes": r["qualification"], "source_run": r["source_run"]} for r in rows]
    write_csv(out / "M1-conditions-and-batches.csv", display_rows)
    contract = dict(conclusion="Quantify the three adaptation components across the complete three-condition, four-batch grid.",
        evidence="12 validated parameter pairs, both execution modes; six old and six newly simulated pairs",
        archetype="quantitative grid", backend="Python/matplotlib", formats=["png","pdf","svg"],
        axes=dict(x="Three GPT-2 context/bandwidth conditions", y="Batch 1,2,4,8 (categorical spacing)",
                  z="Each component duration / its own PAISE batch decode time, percent"),
        statistics="One deterministic seed=7 simulation per condition/mode/batch; no error bars or significance tests",
        risks=["Blue is only standalone input/index layout preparation",
               "Red and yellow include useful fused arithmetic",
               "Bar totals are not 100 percent; other GPU/PIM/transfer work is outside these stacks",
               "GPU-only difference and historical Ideal are not pure DLA counterfactuals",
               "3D occlusion is checked against the matching 2D chart and source CSV",
               "Dagger marks GPU/PIM autoregressive divergence; exact PIM FP16 replay passes but original GPU equivalence fails",
               "Simulation/resource estimates, not measured MI100 results"])
    dump(out / "figure-contract.json", contract)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Patch
    import numpy as np
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("DejaVu Sans", "Liberation Sans", "Arial") if f in fonts), None)
    check(font is not None, "A sans-serif font is required")
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":[font,"DejaVu Sans"],
        "font.size":10,"axes.unicode_minus":False,"svg.fonttype":"none","pdf.fonttype":42})
    paise = {(r["condition"],r["batch"]):r for r in rows if r["mode"] == "paise"}
    totals = [100*r["broad_gpu_adaptation_fraction"] for r in paise.values()]
    zmax = 5*math.ceil(max(totals)/5) + 5
    def save(fig, name):
        for ext in ("png","pdf","svg"):
            fig.savefig(out/(name+"."+ext), dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    fig = plt.figure(figsize=(12.6,8.2))
    ax = fig.add_subplot(111, projection="3d", proj_type="ortho")
    fig.subplots_adjust(left=.03,right=.94,bottom=.24,top=.91)
    xs=[];ys=[];zs=[];heights=[];colors=[]
    for i,c in enumerate(cfg["conditions"]):
        for j,b in enumerate(cfg["batches"]):
            r=paise[c["id"],b]; bottom=0
            for key,_,color in PARTS:
                height=100*r[key]/r["decode_ms"]
                xs.append(i-.28);ys.append(j-.28);zs.append(bottom);heights.append(height);colors.append(color)
                bottom+=height
            ax.text(i,j,bottom+.65,f"{bottom:.2f}%"+("" if r["gpu_tokens_equal"] else "†"),ha="center",fontsize=9)
    ax.bar3d(xs,ys,zs,.56,.56,heights,color=colors,edgecolor="#444444",
             linewidth=.28,shade=False,zsort="average")
    ax.set_xticks(range(3),[c["plot_label"] for c in cfg["conditions"]])
    ax.set_yticks(range(4),[str(b) for b in cfg["batches"]])
    ax.set(xlim=(-.6,2.6),ylim=(-.6,3.6),zlim=(0,zmax))
    ax.set_xlabel("GPT-2 (context / GPU bandwidth)",labelpad=22)
    ax.set_ylabel("batch",labelpad=10)
    ax.set_zlabel("")
    fig.text(ax.get_position().x1+.035,.61,"Share of PAISE decoding time (%)",rotation=90,ha="center",va="center",fontsize=10)
    ax.set_box_aspect((2.6,3.2,2.15));ax.view_init(elev=26,azim=-54)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor((1,1,1,1));axis._axinfo["grid"]["color"]="#dddddd"
    handles=[Patch(facecolor=c,edgecolor="#444444",label=label) for _,label,c in PARTS]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.105),ncol=3,frameon=False,fontsize=10)
    fig.suptitle("M1 layout costs by workload and batch size",fontsize=15,y=.98)
    fig.text(.5,.058,"GPT-2, 4 output steps, seed 7, KV capacity 1024, fixed AS and AV, 512 GB/s GPU–PIM link.",ha="center",fontsize=10)
    fig.text(.5,.025,"Blue denotes layout preparation. Red and yellow include fused arithmetic. The stack measures the combined kernel share.",ha="center",fontsize=9)
    fig.text(.5,-.008,"† GPU and PIM outputs diverged. PIM matched the independent FP16 replay bit for bit. The GPU check is recorded separately.",ha="center",fontsize=9)
    save(fig,"m1-grid-stacked-3d")
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.5),sharey=True)
    fig.subplots_adjust(left=.07,right=.985,bottom=.29,top=.80,wspace=.16)
    for ax,c in zip(axes,cfg["conditions"]):
        rs=[paise[c["id"],b] for b in cfg["batches"]];x=np.arange(4);bottom=np.zeros(4)
        for key,label,color in PARTS:
            vals=np.array([100*r[key]/r["decode_ms"] for r in rs])
            ax.bar(x,vals,bottom=bottom,color=color,width=.62,label=label);bottom+=vals
        for i,val in enumerate(bottom):ax.text(x[i],val+.6,f"{val:.2f}%"+("" if rs[i]["gpu_tokens_equal"] else "†"),ha="center",fontsize=9)
        ax.set_xticks(x,[str(b) for b in cfg["batches"]]);ax.set_xlabel("batch")
        ax.set_ylim(0,zmax);ax.set_title(c["label"],fontsize=11)
        ax.spines[["top","right"]].set_visible(False);ax.set_axisbelow(True);ax.grid(axis="y",color="#eeeeee")
    axes[0].set_ylabel("Share of PAISE decoding time (%)")
    fig.suptitle("Layout cost shares for the same workloads",fontsize=13,y=.96)
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.10),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.025,"Blue shows preparation. Red and yellow include fused work. Values come from a single deterministic simulation.",ha="center",fontsize=9)
    fig.text(.5,-.03,"† GPU token agreement failed. PIM matched the independent FP16 reference exactly.",ha="center",fontsize=9)
    save(fig,"m1-grid-stacked-2d")
    for name,digest in plan["preserved_figures_sha256"].items():
        check(sha(inside(name)) == digest,"Historical figure changed")
    dump(out/"summary.json",dict(status="complete",rows=rows,numerical=proofs,unique_parameter_pairs=12,
        new_parameter_pairs=6,reused_parameter_pairs=6,controls=cfg["controls"],common_resources=signature,
        source_plan_sha256=sha(study/"grid-plan.json"),source_state_sha256=sha(study/"grid-study.json"),
        preserved_figures_sha256=plan["preserved_figures_sha256"],figure_contract=contract,font=font,
        generated_utc=datetime.datetime.now(datetime.UTC).isoformat(),script_sha256=sha(Path(__file__)),
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()))
    md=["# Three conditions and four batch sizes","","The four steps cover contexts S through S+3 at 512 GB/s. Times are in ms. Shares use the total PAISE time across all four batch steps.","",
        "| Condition | B | GPU-only (ms) | PAISE (ms) | Blue (ms) | Red (ms) | Yellow (ms) | Adaptation (%) | Blue (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in cfg["conditions"]:
        for b in cfg["batches"]:
            r=paise[c["id"],b];g=next(x for x in rows if x["condition"]==c["id"] and x["batch"]==b and x["mode"]=="gpu_only")
            md.append(f'| {c["label"]} | {str(b)+("" if r["gpu_tokens_equal"] else "†")} | {g["decode_ms"]:.6f} | {r["decode_ms"]:.6f} | {r["standalone_layout_ms"]:.5f} | {r["fused_output_ms"]:.5f} | {r["fused_masked_update_ms"]:.5f} | {100*r["broad_gpu_adaptation_fraction"]:.2f} | {100*r["standalone_layout_fraction"]:.2f} |')
    md+=["","The two modes cover 12 settings, with six reused and six new pairs. M2, M3 and Ideal were outside the sweep. † marks GPU token divergence. PIM passed the independent FP16 check. Blue covers layout preparation, and the fused kernels include useful arithmetic. The PAISE–GPU gap also reflects other costs."]
    (out/"README.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print("M1_GRID_ANALYSIS",out,"PAIRS",12,"MODE_ROWS",len(rows))
if __name__=="__main__":main()
