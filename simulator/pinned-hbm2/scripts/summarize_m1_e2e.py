#!/usr/bin/env python3
"""Publish only measured/completed M1 evidence; retain explicit scope limitations."""
import argparse,csv,datetime,json,re,subprocess
from pathlib import Path
from run_m1_suite import metrics,records
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir",default="results/m1-e2e")
    parser.add_argument("--output",default="reports/m1-e2e-results.json")
    args=parser.parse_args();parent=(ROOT/args.suite_dir).resolve();output=(ROOT/args.output).resolve()
    if not parent.is_relative_to(ROOT) or not output.is_relative_to(ROOT):parser.error("Keep files inside PAISE")
    state=read(parent/"suite-state.json")
    gate=read(ROOT/"reports/integration-current.json")
    checked={};runs={};rows=[];clock_records=[];cross_hardware_gpu_equal=False
    for hardware,modes in state.get("runs",{}).items():
        runs[hardware]={}
        for mode,relative in modes.items():
            directory=ROOT/relative
            if not (directory/"result.json").exists():continue
            execution=read(directory/"execution.json")
            if not execution.get("completed") or execution.get("exit_code")!=0:continue
            result=read(directory/"result.json");timing=result["timing"];parts=timing["components"]
            initial=sum(p["duration_ticks"] for p in parts if p["phase"]=="initialization")
            initial_dla=sum(p["duration_ticks"] for p in parts if p["phase"]=="initialization" and p["category"]=="dla")
            dla=sum(p["duration_ticks"] for p in parts if p["phase"]=="decode" and p["category"]=="dla")
            rows.append(dict(hardware=hardware,mode=mode,decode_ms=timing["simulated_seconds"]*1000,
                initialization_ms=initial/1e9,initialization_dla_ms=initial_dla/1e9,
                decode_plus_initialization_ms=timing["simulated_seconds"]*1000+initial/1e9,
                runtime_dla_ms=dla/1e9,runtime_dla_fraction=dla/max(1,timing["simulated_ticks"]),
                directory=relative))
            if mode!="gpu_only":
                logs=[Path(x.split("=",1)[1]) for x in (directory/"runner.log").read_text().splitlines()
                      if x.startswith("RUN_DIRECTORY=")]
                text=(logs[-1]/"stdout.log").read_text()
                line=next(x for x in text.splitlines() if x.startswith("PAISE_MEMORY "))
                counts={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
                clock_records.append(dict(hardware=hardware,mode=mode,**counts,
                    matched=counts["backend_cycles"]==counts["gem5_cycles"]>0))
            runs[hardware][mode]=dict(directory=relative,timing=timing,
                layer_count=result["model"]["layers"],operator_checks=result["operator_count_checks"],
                plan=result["plan"],profiles=result["profiles"])
        comparison=parent/("comparison-"+hardware+".json")
        if comparison.exists():checked[hardware]=read(comparison)
    complete=(state["status"]=="passed" and len(checked)>=2 and
              all(x.get("passed") and x.get("complete_comparison") and x.get("ideal_bitwise_equal") for x in checked.values()))
    numerical_reference=False
    if "baseline" in runs and "gpu_only" in runs["baseline"]:
        path=ROOT/runs["baseline"]["gpu_only"]["directory"]/"numerical_reference_check.json"
        numerical_reference=path.exists() and read(path).get("passed",False)
    if all("gpu_only" in runs.get(hw,{}) for hw in ["baseline","half_bandwidth"]):
        a=np.load(ROOT/runs["baseline"]["gpu_only"]["directory"]/"numerical.npz",allow_pickle=False)
        b=np.load(ROOT/runs["half_bandwidth"]["gpu_only"]["directory"]/"numerical.npz",allow_pickle=False)
        cross_hardware_gpu_equal=set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
    native=sorted((ROOT/"results").glob("*-m1-e2e-alignment-fixed-tests"))
    native_passed=bool(native) and read(native[-1]/"metadata.json").get("exit_code")==0
    complete_comparisons={k:v for k,v in checked.items()
        if v.get("passed") and v.get("complete_comparison") and v.get("ideal_bitwise_equal")}
    baseline_ok="baseline" in complete_comparisons
    component_csv=parent/"partial_summary.csv"
    metric_rows=[metrics(ROOT/runs[hw][mode]["directory"])
        for hw in complete_comparisons for mode in ["gpu_only","paise","ideal"]]
    if metric_rows:
        with component_csv.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(metric_rows[0]));writer.writeheader();writer.writerows(metric_rows)
    attempts=[dict(directory=str(run.relative_to(ROOT)),mode=config["arguments"]["mode"],
                   hardware=config["hardware"]["name"],exit_code=meta["exit_code"],wall_seconds=meta["wall_seconds"])
              for run,config,meta in records(parent)]
    accepted=[
        ("gem5/PIM coherent integration",bool(gate.get("integrated_nonzero_gemv_passed"))),
        ("real resident nonuniform GEMV and clocks",bool(gate.get("resident_nonuniform_gemv_passed")) and native_passed),
        ("Scheduler/DLA/IB/KV modules; full baseline plus direct KV probe",baseline_ok and native_passed),
        ("full GPT-2 decoding and independent numerical reference",baseline_ok and numerical_reference),
        ("same workload GPU-only/PAISE comparison",bool(complete_comparisons)),
        ("PAISE/Ideal tensor bit identity",bool(complete_comparisons)),
        ("two hardware configurations, complete hybrid grid",complete and cross_hardware_gpu_equal),
        ("actual E2E/DLA component CSV for completed configurations",bool(complete_comparisons) and component_csv.exists()),
        ("bounded reproducible entry, demonstrated on baseline",baseline_ok and state["arguments"]["run_timeout"]>0 and state["arguments"]["budget_seconds"]>0)]
    clocks_passed=bool(clock_records) and all(x["matched"] for x in clock_records)
    accepted[1]=(accepted[1][0],accepted[1][1] and clocks_passed)
    all_passed=complete and all(ok for _,ok in accepted)
    result=dict(updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        project="/home/lizr/projects/PAISE",branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip(),
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        parameterized_m1_smoke_operational=all_passed,
        paper_reproduction_passed=False,
        scope="GPT-2-small full 12-layer, deterministic untrained tensors, short decoding, architectural GPU model",
        acceptance=[dict(id=i+1,item=item,passed=ok) for i,(item,ok) in enumerate(accepted)],
        completed_comparison_hardware=list(complete_comparisons),
        pending_work=["half_bandwidth/paise: prior attempt exit124 at 900 seconds", "half_bandwidth/ideal: not run"] if not complete else [],
        acceptance_scope="Baseline full decoding and direct KV probes passed; criterion7 requires both complete hardware grids",
        all_attempts=attempts,
        measured_simulation_wall_seconds=sum(a["wall_seconds"] for a in attempts),
        suite=state,comparisons=checked,runs=runs,summary=rows,backend_clocks=clock_records,
        independent_gpu_reference_passed=numerical_reference,cross_hardware_gpu_bitwise_equal=cross_hardware_gpu_equal,
        gpu_calibration=dict(empirical_MI100=False,prediction_error=None,
            interpretation="resource-model sensitivity only; no device-performance claim"),
        hardware_variation="GPU memory bandwidth and DLA store producer bandwidth both change 512 to256GB/s",
        transfer_model_scope="producer rate limits matrix/KV stores; kernel operand/result stages use actual PIM DRAM commands, no separate uniform bidirectional-link limiter",
        llama2=dict(shape_and_code_present=True,numerical_decoding_tested=False,simulated=False),
        initialization_policy="separately measured; excluded from decode ROI; plus-initialization column provided",
        failures_preserved="old nonuniform/PAISE mismatch and all prior attempts remain in results and suite history")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    if rows:
        with (parent/"scope_summary.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(parameterized_m1_smoke_operational=all_passed,paper_reproduction=False,
                          suite_status=state["status"],output=str(output)),ensure_ascii=False))
    return 0 if all_passed else 2
if __name__=="__main__":raise SystemExit(main())
