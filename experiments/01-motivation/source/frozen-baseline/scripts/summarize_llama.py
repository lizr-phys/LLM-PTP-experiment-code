#!/usr/bin/env python3
"""Summarize completed Llama pure-simulation runs without launching experiments."""
import argparse,csv,datetime,hashlib,json,re,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_m1_suite import metrics,source_fingerprint,sha
from compare_paise import clocks
from compare_m1 import compare

def read(path):return json.loads(path.read_text())
def require(condition,message):
    if not condition:raise RuntimeError(message)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result-dir",required=True)
    p.add_argument("--diagnostic-dir",default="results/llama-simulation-20261020")
    a=p.parse_args();parent=(ROOT/a.result_dir).resolve();diag=(ROOT/a.diagnostic_dir).resolve()
    require(parent.is_relative_to(ROOT) and diag.is_relative_to(ROOT),"Keep evidence in project")
    state=read(parent/"validation-state.json")
    require(state["simulation_wall_seconds"]<=state["arguments"]["budget_seconds"],"Approved budget exceeded")
    require(state["status"]=="functional_passed","Full-model validation has not passed")
    comparison=read(parent/"ideal-comparison.json");require(comparison["passed"],"Three-mode check failed")
    require(comparison["ideal_bitwise_equal"],"Ideal altered numerical results")
    comparison=compare({mode:ROOT/state["runs"][variant] for mode,variant in
                        (("gpu_only","gpu_only"),("paise","as_av"),("ideal","ideal"))})
    gate=read(ROOT/"reports/integration-current.json")
    require(gate["integrated_nonzero_gemv_passed"] and gate["resident_nonuniform_gemv_passed"],"Integration failed")
    binary=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
    require(binary==gate["gem5_sha256"],"Binary differs from integration gate")
    require(all(sha(ROOT/k)==v for k,v in gate["bridge_sha256"].items()),"Bridge source changed")
    idle=read(diag/"idle-equivalence02/validation.json");require(idle["passed"],"Idle equivalence failed")
    capacity_files=sorted(diag.glob("capacity4096-probe*/result.json"))
    require(bool(capacity_files),"Full-capacity attention result missing")
    capacity_result=capacity_files[-1]
    maximum=read(capacity_result)
    require(maximum["passed"] and maximum["capacity"]==4096 and maximum["heads"]==32 and maximum["head_dim"]==128,
            "Full-capacity attention evidence missing")
    half=read(diag/"half-bandwidth-probe/result.json");require(half["passed"],"Half-bandwidth check failed")
    source=source_fingerprint();rows=[];clock={};artifacts={};run_commits={}
    def artifact(path):
        path=path.resolve();require(path.is_relative_to(ROOT) and path.is_file(),"Artifact missing: "+str(path))
        artifacts[str(path.relative_to(ROOT))]=sha(path)
    arrays={}
    for variant in ("gpu_only","as_av","ideal"):
        run=ROOT/state["runs"][variant];r=read(run/"result.json");v=read(run/"versions.json")
        run_commits[variant]=v["git"][0]["head"]["output"].strip()
        execution=read(run/"execution.json")
        require(execution["completed"] and execution["exit_code"]==0,"Incomplete run")
        require(v["gem5_sha256"]==binary,"Full-run binary mismatch")
        require({k:x for k,x in v["inputs"].items() if k in source}==source,"Full-run source mismatch")
        require((r["model"]["layers"],r["model"]["hidden"],r["model"]["heads"],r["model"]["intermediate"])==
                (32,4096,32,11008),"Incorrect full model")
        require(r["pim_kv_capacity"]==64 and r["data_kind"]=="deterministic_untrained_full_shape","Wrong accepted scope")
        require(all(c["complete"] and c["layer_count"]==32 for c in r["operator_count_checks"]),"Incomplete graph")
        require([c["cache_length"] for c in r["workload_checks"]]==[3,4],"KV growth incorrect")
        count=sum(int(np.prod(shape)) for shape in r["generated_weight_shapes"].values())
        require(count==6738415616,"Actual generated parameter shapes do not cover 7B network")
        row=metrics(run);row.update(variant=variant,parameter_elements=count,peak_host_rss_kib=r["peak_host_rss_kib"],
            runtime_dla_ms=row["dla_ticks"]/r["hardware"]["tick_hz"]*1000,
            initialization_ms=sum(x["duration_ticks"] for x in r["timing"]["components"] if x["phase"]=="initialization")/r["hardware"]["tick_hz"]*1000)
        rows.append(row);arrays[variant]=np.load(run/"numerical.npz",allow_pickle=False)
        if variant!="gpu_only":clock[variant]=clocks(run)
        for name in ("result.json","versions.json","execution.json","numerical.npz","operators.csv","tokens.csv","workload_calls.json","runner.log"):
            artifact(run/name)
        raw=Path(next(s.split("=",1)[1] for s in (run/"runner.log").read_text().splitlines() if s.startswith("RUN_DIRECTORY=")))
        artifact(raw/"stdout.log");artifact(raw/"metadata.json")
        require(read(raw/"metadata.json")["wall_seconds"]<=state["arguments"]["run_timeout"],"Per-run budget exceeded")
    require(all(arrays["as_av"][k].dtype==arrays["ideal"][k].dtype and
                arrays["as_av"][k].shape==arrays["ideal"][k].shape and
                arrays["as_av"][k].tobytes()==arrays["ideal"][k].tobytes() for k in arrays["as_av"].files),
            "Ideal bit patterns differ")
    with (parent/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    unit=(diag/"unit-attempt02.log").read_text()
    require("Ran 5 tests" in unit and unit.rstrip().endswith("OK"),"Llama unit tests missing")
    native=(diag/"native-regression.log").read_text();require("100% tests passed" in native,"Native regression failed")
    for path in [parent/"validation-state.json",parent/"ideal-comparison.json",parent/"comparison.json",parent/"summary.csv",
                 diag/"idle-equivalence02/validation.json",capacity_result,
                 diag/"half-bandwidth-probe/result.json",diag/"unit-attempt02.log",diag/"native-regression.log",
                 ROOT/"reports/integration-current.json"]:
        artifact(path)
    for name in ("summarize_llama.py","run_m1_suite.py","compare_m1.py","compare_paise.py","check_readiness.py"):
        artifact(ROOT/"scripts"/name)
    artifact(diag/"authorization-rerun-20261021.json")
    gpt=read(ROOT/"reports/history/20261020-before-llama/paise-paper-status.json")
    require(gpt["functional_passed"],"Historical full GPT2 reference unavailable")
    for path in gpt["run_paths"].values():
        for name in ("result.json","numerical.npz","execution.json"):artifact(ROOT/path/name)
    report=dict(schema_version=1,generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        run_commits=run_commits,summary_script_sha256=sha(Path(__file__)),
        acceptance="pure_simulation; physical-device measurements are not a prerequisite",
        status="passed",ready_for_M1_pure_simulation=True,M1_experiments_started=any((ROOT/"results").glob("m1-*/study-state.json")),
        llama_full_shape_passed=True,llama_pretrained=False,parameter_elements=6738415616,
        scope="32 layers/4096 hidden/11008 FFN/32 heads, S3/O2/B1/seed7, PIM KV reservation64, deterministic untrained weights",
        variants=state["runs"],rows=rows,comparison=comparison,clocks=clock,
        generated_tokens={k:v["tokens"].tolist() for k,v in arrays.items()},
        full_model_wall_seconds=state["simulation_wall_seconds"],
        full_capacity_attention_passed=True,half_bandwidth_attention_passed=True,
        weight_generation="quantile16: deterministic discrete Gaussian FP16; all parameter matrices materialized",
        accuracy_scope="declared resource model and DLA SIMT trace; model-internal M1 comparisons",
        per_run_timeout_seconds=state["arguments"]["run_timeout"],full_run_budget_seconds=state["arguments"]["budget_seconds"],
        idle_equivalence=idle,full_capacity_attention_scope="One attention block,32heads/head_dim128,KV reservation4096 with active lengths3/4; not a full32-layer 4096-context experiment",
        half_bandwidth_attention_scope="One attention block on gpu_trace_256; not a full-model parameter scan",
        gpt2=dict(status="historical full pretrained12-layer pass; current shared backend and clock paths regression-tested",
                  code_commit=gpt["source_commit"],runs=gpt["run_paths"],full_rerun_this_stage=False),
        source_fingerprint=source,bridge_sha256=gate["bridge_sha256"],gem5_sha256=binary,artifact_sha256=artifacts,
        paper_performance_reproduced=False,original_long_sequence_grid_run=False,
        limitations=["Llama weights are deterministic and untrained; text quality is outside scope",
                     "Full32-layer short run reserves64 PIM KV positions; 4096 checked only at attention-block level",
                     "No full-model two-bandwidth scan; basic second-configuration path verified",
                     "GPU/DLA execution follows the declared resource and SIMT model; no native GPU ISA execution",
                     "Exclusive idle optimization supports the serial tensor driver; no concurrent CPU/PIM observers"],
        documentation="docs/15-llama-simulation.md")
    (ROOT/"reports/llama-simulation-current.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print("LLAMA_SUMMARY_PASSED",parent/"summary.csv")
    for row in rows:print(row["variant"],row["decode_ms"],"ms; DLA",row["runtime_dla_ms"],"ms")
    return 0
if __name__=="__main__":raise SystemExit(main())
