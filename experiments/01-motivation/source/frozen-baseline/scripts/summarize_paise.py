#!/usr/bin/env python3
"""Rebuild a source-checked PAISE functional handoff from existing evidence only."""
import argparse,csv,datetime,json,subprocess,sys
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_m1_suite import CORE,source_fingerprint,records,metrics,sha
from compare_paise import clocks
from compare_m1 import compare,require

def read(path):return json.loads(path.read_text())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir",default="results/paise-final")
    parser.add_argument("--dla-evidence",help="Completed bounded pure-simulation short suite")
    args=parser.parse_args()
    parent=(ROOT/args.result_dir).resolve()
    require(parent.is_relative_to(ROOT),"Results must remain inside PAISE")
    state=read(parent/"validation-state.json")
    require(state["status"]=="functional_passed","Bounded validation has not passed")
    comparison=read(parent/"comparison.json")
    require(comparison["functional_passed"] and comparison["complete_method_grid"],"Incomplete method grid")
    source=source_fingerprint()
    binary=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
    gate=read(ROOT/"reports/integration-current.json")
    bridge_current=gate["gem5_sha256"]==binary and all(sha(ROOT/k)==v for k,v in gate["bridge_sha256"].items())
    runs={k:ROOT/v for k,v in state["runs"].items()}
    current=True;rows=[];numerical={};clock_checks={}
    for variant,run in runs.items():
        version=read(run/"versions.json")
        current &= version["gem5_sha256"]==binary
        current &= {k:v for k,v in version["inputs"].items() if k.startswith(CORE)}==source
        result=read(run/"result.json")
        row=metrics(run);row["variant"]=variant
        row["runtime_dla_ms"]=row["dla_ticks"]/result["hardware"]["tick_hz"]*1000
        initial=sum(c["duration_ticks"] for c in result["timing"]["components"] if c["phase"]=="initialization")
        row["initialization_ms"]=initial/result["hardware"]["tick_hz"]*1000
        row["decode_plus_initialization_ms"]=row["decode_ms"]+row["initialization_ms"]
        row["decode_latency_change_percent_vs_gpu"]=100*(row["decode_ms"]/comparison["timing"]["gpu_only"]["decode_ms"]-1)
        rows.append(row)
        if variant in ("as_only","as_av"):
            numerical[variant]=compare({"gpu_only":runs["gpu_only"],"paise":run})
            clock_checks[variant]=clocks(run)
        elif variant=="ideal":
            numerical[variant]=compare({"gpu_only":runs["gpu_only"],
                "paise":runs["as_av"],"ideal":run})
            clock_checks[variant]=clocks(run)
    tests=[]
    for label in ["paise-final-scheduler","paise-final-paper-contract",
                  "paise-final-clock","paise-final-reference",
                  "paise-aquabolt-native-tests-fixed",
                  "paise-aquabolt-integration-regression"]:
        candidates=sorted((ROOT/"results").glob("*-"+label))
        require(bool(candidates),"Missing test: "+label)
        p=candidates[-1];m=read(p/"metadata.json")
        require(m["exit_code"]==0,"Test failed: "+label)
        tests.append(dict(label=label,path=str(p.relative_to(ROOT)),exit_code=m["exit_code"],
                          wall_seconds=m["wall_seconds"],command=m.get("argv"),outcome=m.get("outcome"),
                          evidence_scope="historical evidence; review original metadata and source scope"))
    report=dict(schema_version=1,generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip(),
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        scope="Full pretrained GPT2 12-layer S3/O2/B1/seed7; 1.2GHz Fig13 mapping; PAISE before M1",
        basic_functional_reproduction_passed=bool(current and bridge_current),
        full_model_on_clock_mapping_hardware_verified=all(
            read(run/"result.json")["hardware"]["pim"]["mapping"]=="Scheme9" and
            read(run/"result.json")["hardware"]["tick_hz"]//
                read(run/"result.json")["hardware"]["pim"]["cycle_ticks"]==1200000000
            for run in runs.values()),
        ideal_runtime_dla_only_verified="ideal" in numerical,
        gpu_timing_status=read(runs["gpu_only"]/"result.json").get("gpu_timing_status"),
        functional_passed=True,results_match_current_core=bool(current),
        integration_bridge_matches_validated_gate=bridge_current,
        paper_reproduction_complete=False,paper_performance_reproduced=False,M1_postponed=True,
        weights=read(ROOT/"reports/pretrained-checkpoint.json"),
        authorization=read(parent/"authorization-scope.json") if (parent/"authorization-scope.json").exists()
            else read(ROOT/"reports/paise-final-authorization.json"),
        simulation_wall_seconds_all_attempts=state["simulation_wall_seconds"],
        run_paths=state["runs"],summary_csv=str((parent/"paper-summary.csv").relative_to(ROOT)),
        rows=rows,numerical=numerical,clocks=clock_checks,tests=tests,
        independent_reference=read(ROOT/"results/pretrained-functional-final-20261019/reference-result.json"),
        paper_hardware_short_validation=read(ROOT/"reports/paper-hardware-current.json") if (ROOT/"reports/paper-hardware-current.json").exists() else None,
        caveats=["Full grid matches Fig13 mapping and 1.2GHz only; capacity/DRAM cycles and GPU/host still differ from paper",
                 "GPU resources are parameterized, MI100 prediction error unknown; host HIP costs absent",
                 "Explicit Fig15 arms tested; Algorithm1 author cost coefficients unavailable",
                 "Official external framework comparison has not been run",
                 "S3/O2 does not reproduce Fig15 S100/O10..660 ten-repeat performance",
                 "Pretrained Llama2 and TableII are unverified",
                 "Hardware JSON pretrained_weights=false is a historical default assumption; result.data_kind and weights SHA identify this pretrained run"])
    report["generated_tokens"]={name:np.load(run/"numerical.npz",allow_pickle=False)["tokens"].tolist()
                                for name,run in runs.items()}
    if args.dla_evidence:
        directory=(ROOT/args.dla_evidence).resolve()
        require(directory.is_relative_to(ROOT),"DLA evidence outside PAISE")
        short=read(directory/"validation.json")
        require(short["status"]=="passed" and short["hardware_numerical_equal"],"Short DLA suite not passed")
        require(all(record["exit_code"]==0 for record in short["records"]),"Failed short record")
        require(short["source_sha256"]["src/paise/dla_trace.py"]==sha(ROOT/"src/paise/dla_trace.py"),
                "DLA model changed after short suite")
        report.update(pure_simulation_baseline_passed=bool(current and bridge_current),
            gpu_dla_simulation_passed=True,native_gfx9_isa=False,host_gpu_required=False,
            dla_short_evidence=str(directory.relative_to(ROOT)),dla_short_summary=short["comparison"],
            dla_short_wall_seconds=short["wall_seconds"],
            source_fingerprint=source,
            caveats=report["caveats"]+[
                "DLA is a reconstructed SIMT trace program, not original author GPU kernel or native gfx9 execution",
                "GPU internals use the trace event queue; gem5 advances the resulting interval; GPU packets do not traverse Ruby",
                "L1 bypass, cold-per-operation cache, write-through and parameterized memory latency are declared model assumptions",
                "Only one full-model hardware configuration; two configurations verified at DLA and attention-block level",
                "Original paper performance remains unmatched; do not tune delays to force its speedup"],
            short_unit_tests_log="results/dla-simulation-20261020/tests-attempt02.log",
            current_legacy_scheduler_log="results/dla-simulation-20261020/legacy-scheduler-fixed.log",
            current_legacy_layout_log="results/dla-simulation-20261020/legacy-layout.log")
        report["delivery_scope"]="Runnable pure-simulation GPT2 functional baseline with trace DLA; paper performance incomplete"
    report["llama_verified_scope"]="plan_only; no pretrained loader or full-model run"
    report["llama_plan"]="reports/llama-plan-only.json"
    report["delivery_scope"]="Final GPT2 functional baseline for code study; paper performance incomplete; M1 postponed"
    report["original_repositories"]=[]
    for name,expected in [("gem5","f5c5a6e390f55dd5984977815bf9d0bd05da6945"),
        ("PIMSimulator","3703d1f19c8f027360cc33a3243eb271e3bb6898"),
        ("gem5-and-PIMSimulator-2026","f8e96f8389c53de6a7bb0be4615b27a780879b86")]:
        path=Path("/home/lizr/workspace")/name
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=path,text=True).strip()
        status=subprocess.check_output(["git","status","--porcelain=v1"],cwd=path,text=True)
        require(head==expected and not status,"Original repository changed: "+name)
        report["original_repositories"].append(dict(path=str(path),head=head,clean=True))
    audit_path=ROOT/"reports/paise-regression-audit.json"
    if audit_path.exists():
        audit=read(audit_path)
        if audit["run_paths"]==state["runs"] and audit["binary_sha256"]==binary:
            report.update({k:v for k,v in audit.items() if k not in
                           ("run_paths","binary_sha256","generated_at")})
            report["regression_audit_path"]="reports/paise-regression-audit.json"
    require(current and bridge_current,"Evidence does not match current sources/binary")
    output=ROOT/"reports/paise-paper-status.json"
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    with (parent/"paper-summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(functional_passed=True,report=str(output),rows=rows),ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":raise SystemExit(main())
