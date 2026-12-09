#!/usr/bin/env python3
"""Qualify a historical measured host-control scenario against exact native traces.

The measured controller substitutes for, rather than adds to, the architectural
control estimate. This is a frozen-device-service synthesis, not a new coupled
PIM+CPU timing measurement or a full-LLM benchmark.
"""
import argparse,csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def csvread(p):
    with Path(p).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);a=p.parse_args()
    out=Path(a.output);out.mkdir(exist_ok=False)
    overhead=ROOT/"results/r2c2-control-overhead-20261104-v3"
    native=ROOT/"results/r2c2-matched-20261104/cases"
    fixed=native/"b8-c128-s7-d-99-paper-e2000-r32";online=native/"b8-c128-s7-d-99-online-e2000-r32"
    trace=next(x for x in read(overhead/"traces.json") if x["name"]=="b8-c128")
    results={k:read(d/"result.json") for k,d in (("fixed",fixed),("online",online))}
    sources=[overhead/"traces.json",overhead/"collector.json",overhead/"analysis/control-costs.csv",
             overhead/"analysis/validation.json"]
    for key,d in (("fixed",fixed),("online",online)):
        sources+=[d/"result.json",d/"execution.json",d/"observations.csv"]
        result=results[key]
        assert result["status"]=="passed" and result["batch"]==8 and result["context"]==128 and result["samples"]==32
        execution=read(d/"execution.json")
        # Old worker schema records the native process exit independently.
        exitcode=execution.get("exit_code",execution.get("returncode",execution.get("return_code")))
        assert exitcode==0,"native worker did not exit successfully"
        obs=[x for x in csvread(d/"observations.csv") if x["phase"]=="evaluation"]
        actual=[[[x["operator"],int(x["actual_ticks"])] for x in obs if int(x["stage_step"])==i]
                for i in range(1,33)]
        expected=trace["fixed_steps"] if key=="fixed" else trace["steps"]
        assert actual==expected,"host benchmark did not use this exact normal-task trace"
        assert trace["formal_ticks"][key]==result["evaluation_ticks"]
        assert trace["total_ticks"][key]==result["total_ticks"]
        for op in ("AS","AV"):
            first=next(x for x in obs if x["operator"]==op)
            assert float(first["prediction_base"])==trace["prediction"][op]
            assert float(first["gpu_cost_ticks"])==trace["gpu"][op]
    collector=read(overhead/"collector.json")
    assert collector["status"]=="passed" and collector["completed_processes"]==7
    table=csvread(overhead/"analysis/control-costs.csv");rows=[]
    for key in ("fixed","online"):
        row=next(x for x in table if x["name"]=="b8-c128" and x["variant"]==key)
        D=results[key]["evaluation_ticks"]/trace["tick_hz"]*1e6
        H=float(row["control_wall_us_per_32_tasks"])
        rows.append(dict(policy=key,native_device_block_us=D,historical_measured_host_control_us=H,
            serial_block_estimate_us=D+H,controller_setup_us=float(row["setup_wall_us_per_controller"]),
            host_control_low95=float(row["control_wall_us_per_32_tasks_low95"]),
            host_control_high95=float(row["control_wall_us_per_32_tasks_high95"])))
    ratio=rows[0]["serial_block_estimate_us"]/rows[1]["serial_block_estimate_us"]
    report=dict(status="passed_exact_trace_compatibility",rows=rows,
        serial_block_speedup_point_estimate=ratio,
        device_block_speedup=rows[0]["native_device_block_us"]/rows[1]["native_device_block_us"],
        extra_measured_host_control_us=rows[1]["historical_measured_host_control_us"]-rows[0]["historical_measured_host_control_us"],
        controls=dict(batch=8,context=128,KV_capacity=1024,normal_tasks=32,prediction_bias=-.99,seed=7),
        measured_input_path_compatible=True,
        source_scope="Existing 7-process CPython timing from 2026-11-04 on the local VM; actual native PIM/GPU-resource trace matched byte-for-byte as scalar task inputs",
        cost_scope="Normal choose/observe controller core; replaces architecture control-price scenario. One-time paper planning, runtime/API communications and full-model computation are outside this window.",
        frozen_service_warning="Adding host delay can change DRAM history; no new coupled native run is claimed. Do not treat this point synthesis or the individual host intervals as a full-system confidence interval.",
        interpretation="The underprediction stress result remains positive after measured controller-core cost in this conditional scenario; it is not natural-error/full-decode/selected-paper-rule evidence.",
        paper_formula_selected=False,formal_three_mechanism_completed=False,
        artifact_sha256={str(p):sha(p) for p in sources},source_sha256=sha(__file__))
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k not in ("artifact_sha256",)}))
    return 0
if __name__=="__main__":raise SystemExit(main())
