#!/usr/bin/env python3
"""Audit public PAISE data and identifiability; never modifies hardware timing."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table_checks(evidence):
    result = []
    for values in evidence["table6"]["records"]:
        row = dict(zip(evidence["table6"]["columns"], values))
        i, p, o = row["input_dla_us"], row["pim_gemm_us"], row["output_dla_us"]
        calc = 100*(i+o)/(i+p+o)
        # Each printed integer time is rounded to the nearest microsecond.
        low = 100*(i+o-1)/(i+o-1+p+0.5)
        high = 100*(i+o+1)/(i+o+1+p-0.5)
        pub = row["published_overhead_percent"]
        row.update(total_us=i+p+o, calculated_overhead_percent=calc,
                   interval_from_rounding_percent=[low, high],
                   rounding_consistent=(low-0.05 <= pub <= high+0.05))
        result.append(row)
    return result


def nnls_two(x, y):
    """Exact small nonnegative least-squares problem; two aggregate terms."""
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    candidates = [np.array([max(float(y.mean()), 0), 0]),
                  np.array([0, max(float(x[:, 1]@y/(x[:, 1]@x[:, 1])), 0)])]
    if np.all(beta >= 0):
        candidates.append(beta)
    return min(candidates, key=lambda z: float(np.sum((x@z-y)**2)))


def aggregate_fit(rows, config):
    chosen = [r for r in rows if r["panel"] == config["fit_panel"] and r["mode"] == config["fit_mode"]]
    if len(chosen) < 8:
        raise ValueError("Insufficient independent output lengths")
    n = np.array([int(r["output_tokens"]) for r in chosen])
    y = np.array([float(r["value"]) for r in chosen])
    tolerance = np.array([float(r["coordinate_tolerance_value"]) for r in chosen])
    train = n % 40 < 20
    x = np.column_stack([np.ones(len(n)), n-config["reference_tokens"]])
    if np.linalg.matrix_rank(x[train]) != 2 or train.all() or not train.any():
        raise ValueError("Invalid fit split")
    beta = nnls_two(x[train], y[train])
    pred = x@beta
    test = ~train
    residual = pred[test]-y[test]
    # Valid for this interior least-squares solution; not a sampling CI.
    bounds = abs(np.linalg.pinv(x[train]))@tolerance[train] if np.all(beta > 0) else None
    summary = dict(model=config["model"], coefficients={"a_seconds":float(beta[0]), "b_seconds_per_output_token":float(beta[1])},
        train_lengths=n[train].tolist(), held_out_lengths=n[test].tolist(),
        training_rank=int(np.linalg.matrix_rank(x[train])),
        held_out_rmse_seconds=float(np.sqrt(np.mean(residual**2))),
        held_out_mape_percent=float(100*np.mean(abs(residual)/y[test])),
        held_out_max_absolute_error_seconds=float(max(abs(residual))),
        coordinate_only_parameter_sensitivity=None if bounds is None else bounds.tolist(),
        scope="Aggregate interpolation of published GPU-only markers with unknown batch. No GPU/DLA hardware calibration.",
        statistical_confidence_interval=None, hardware_parameters_identified=False,
        runtime_calibration_allowed=False)
    predictions = [dict(output_tokens=int(ni), split="train" if ti else "held_out",
        published_digitized_seconds=float(yi), predicted_seconds=float(pi),
        residual_seconds=float(pi-yi), coordinate_tolerance_seconds=float(ei))
        for ni,ti,yi,pi,ei in zip(n,train,y,pred,tolerance)]
    return summary, predictions


def cross_panel_check(rows):
    """Determine the plotted percent definition without treating it as a fit target."""
    seconds = {(r["mode"], int(r["output_tokens"])): float(r["value"])
               for r in rows if r["metric"] == "end_to_end_seconds"}
    checked = []
    for r in rows:
        if r["panel"] != "15d":
            continue
        mode, n = r["mode"], int(r["output_tokens"])
        if (mode, n) not in seconds or ("gpu_only", n) not in seconds:
            continue
        gpu, pim = seconds["gpu_only", n], seconds[mode, n]
        reduction = 100*(1-pim/gpu)
        throughput = 100*(gpu/pim-1)
        checked.append(dict(mode=mode,output_tokens=n,reported_percent=float(r["value"]),
            recomputed_latency_reduction_percent=reduction,
            actual_throughput_increase_percent=throughput,
            difference_percentage_points=reduction-float(r["value"])))
    peak = max((r for r in rows if r["panel"] == "15d"),key=lambda r:float(r["value"]))
    return dict(pairs_checked=len(checked),
        max_latency_reduction_discrepancy_percentage_points=max(abs(r["difference_percentage_points"]) for r in checked),
        definition_supported="100*(T_gpu-T_paise)/T_gpu; latency reduction, despite throughput caption",
        largest_digitized_marker=dict(mode=peak["mode"],output_tokens=int(peak["output_tokens"]),percent=float(peak["value"])),
        used_for_fit=False,comparisons=checked)


def identifiability(evidence):
    # Even a measured DLA total alone does not distinguish these three costs.
    design = np.array([[1., 1., 1.]])
    rank = int(np.linalg.matrix_rank(design))
    scenarios = []
    for values in evidence["table6"]["records"]:
        model, batch, op, i, pim, o, _ = values
        dla = i+o
        scenarios.append(dict(model=model,batch=batch,operator=op,reported_dla_us=dla,
            reported_middle_us=pim,reported_sum_us=dla+pim,
            fixed_or_compute_dominated_half_bandwidth_sum_us=dla+pim,
            memory_dominated_half_bandwidth_sum_us=2*dla+pim))
    return dict(observation_model="DLA_total = launch_or_fixed + memory + compute",
        parameters=["launch_or_fixed","memory","compute"], design_matrix=design.tolist(),
        rank=rank, nullity=3-rank, unique_solution=False,
        assumptions=["All components nonnegative",
            "Additive, serialized costs in this diagnostic model",
            "Only the memory component doubles when effective memory bandwidth halves",
            "PIM and all other stages fixed; no end-to-end overlap inference"],
        bandwidth_bounds_kind="Conditional feasible bounds, not experimental confidence intervals",
        scenarios=scenarios)


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"configs/calibration/public_fig15.json")
    p.add_argument("--evidence",type=Path,default=ROOT/"data/public/paise-2025/evidence.json")
    p.add_argument("--markers",type=Path,default=ROOT/"data/public/paise-2025/figure15-markers.csv")
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    evidence=json.loads(a.evidence.read_text())
    config=json.loads(a.config.read_text())
    if config["runtime_calibration_allowed"]:
        raise SystemExit("This analysis cannot authorize runtime timing calibration")
    with a.markers.open() as f:
        rows=list(csv.DictReader(f))
    checks=table_checks(evidence)
    fit,pred=aggregate_fit(rows,config)
    identity=identifiability(evidence)
    cross=cross_panel_check(rows)
    arch=evidence["hardware_public_sources"][1]
    cu=evidence["hardware_public_sources"][0]["compute_units"]
    ceilings={name:cu*1.2e9*arch[key]/1e12 for name,key in [
        ("fp16_matrix_tflops_at_1200mhz","fp16_matrix_flops_per_cu_cycle"),
        ("fp32_vector_tflops_at_1200mhz","fp32_vector_flops_per_cu_cycle")]}
    result=dict(status="public_evidence_audit_complete_runtime_calibration_unresolved",
        table6_rounding_consistency=checks, aggregate_gpu_fit=fit,identifiability=identity,
        figure15_cross_panel_check=cross,
        clock_adjusted_theoretical_ceilings=ceilings,
        measured_gpu_profile=False,paise_performance_reproduced=False,m1_physical_calibration_ready=False,
        limitations=evidence["table6"]["unknowns"]+evidence["fig15"]["unknowns"]+evidence["source_conflicts"],
        versions=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
            git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()),
        inputs={str(x.relative_to(ROOT) if x.is_relative_to(ROOT) else x):sha256(x) for x in [a.config,a.evidence,a.markers]},
        command=[sys.executable,*sys.argv])
    (a.output_dir/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
    write_csv(a.output_dir/"aggregate-fit.csv",pred)
    write_csv(a.output_dir/"bandwidth-feasible-bounds.csv",identity["scenarios"])
    (a.output_dir/"summary.txt").write_text(
        "Public paper evidence only. No simulator calibration applied.\n"
        f"Table VI rounding checks: {sum(r['rounding_consistent'] for r in checks)}/{len(checks)}\n"
        f"GPU-only aggregate held-out MAPE: {fit['held_out_mape_percent']:.4f}%\n"
        f"Component parameter rank/nullity: {identity['rank']}/{identity['nullity']}\n"
        "Half-bandwidth bounds are conditional scenarios, not measured predictions.\n"
        "M1 physical calibration ready: false\n")
    print((a.output_dir/"summary.txt").read_text(),end="")


if __name__=="__main__":
    main()
