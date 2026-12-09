#!/usr/bin/env python3
"""Validate completed same-workload/same-hardware runs before M1 comparison."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CORE=("src/paise/","src/pim/","configs/hardware/","configs/models/","configs/gem5/")
def require(condition,message):
    if not condition:raise ValueError(message)
def validate_pim_reference(path, run, steps):
    path=Path(path)
    report=json.loads(path.read_text())
    require(report.get("status")=="matched","PIM FP16 reference did not match")
    require(Path(report["original_run"]).resolve()==run.resolve(),"PIM reference target mismatch")
    require(report["numerical_sha256"]==hashlib.sha256((run/"numerical.npz").read_bytes()).hexdigest(),
            "PIM reference numerical artifact changed")
    require(report["versions_sha256"]==hashlib.sha256((run/"versions.json").read_bytes()).hexdigest(),
            "PIM reference version record changed")
    checks=report["checks"]
    require(len(checks)==steps and [c["token"] for c in checks]==list(range(steps)),
            "PIM reference did not cover every token")
    require(all(c.get("logits_bitwise_equal") and c.get("hidden_bitwise_equal") and c.get("tokens_equal")
                for c in checks) and all(report["cache_equal"].values()),"PIM reference arrays differ")
    required={"tests/replay_pim_fp16.py","src/paise/model.py","src/paise/pretrained.py",
              "vendor/gem5-pim/ext/pimsim/PIMSimulator/src/PIMBlock.cpp",
              "vendor/gem5-pim/ext/pimsim/PIMSimulator/lib/half.h"}
    require(required<=set(report["source_sha256"]),"Incomplete reference provenance")
    for name,digest in report["source_sha256"].items():
        source=(ROOT/name).resolve()
        require(source.is_relative_to(ROOT),"Reference source outside PAISE")
        require(hashlib.sha256(source.read_bytes()).hexdigest()==digest,"PIM reference source changed: "+name)
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),passed=True)

def compare(roots,pim_reference=None):
    results={};arrays={};versions={}
    for mode,path in roots.items():
        execution=json.loads((path/"execution.json").read_text())
        require(execution.get("completed") and execution.get("exit_code")==0,f"Incomplete {mode}")
        results[mode]=json.loads((path/"result.json").read_text())
        require(results[mode]["status"]=="executed" and results[mode]["mode"]==mode,f"Invalid mode {mode}")
        arrays[mode]=np.load(path/"numerical.npz",allow_pickle=False)
        versions[mode]=json.loads((path/"versions.json").read_text())
    reference_proof=None
    if pim_reference is not None:
        reference_proof=validate_pim_reference(pim_reference,roots["paise"],results["paise"]["output_length"])
    ref=results["gpu_only"]
    for mode,result in results.items():
        for key in ["model","seed","batch","input_length","output_length","hardware",
                    "precision","data_kind","weights_sha256","boundary","operator_count_checks"]:
            require(result[key]==ref[key],f"Workload/hardware mismatch {mode}: {key}")
        require(result.get("pim_kv_capacity",result["model"]["max_sequence"])==
                ref.get("pim_kv_capacity",ref["model"]["max_sequence"]),"PIM KV reservation mismatch")
        require([(x["token"],x["cache_length"]) for x in result["workload_checks"]]==
                [(x["token"],x["cache_length"]) for x in ref["workload_checks"]],"KV/token growth mismatch")
        require(versions[mode]["gem5_sha256"]==versions["gpu_only"]["gem5_sha256"],"Binary mismatch")
        core={k:v for k,v in versions[mode]["inputs"].items() if k.startswith(CORE)}
        reference={k:v for k,v in versions["gpu_only"]["inputs"].items() if k.startswith(CORE)}
        require(core==reference and bool(core),"Numerical/timing source mismatch")
        timing=result["timing"]
        require(timing["end_tick"]-timing["start_tick"]==timing["simulated_ticks"]==
                timing["exclusive_intervals_sum_ticks"],"Timeline accounting mismatch")
        require(all(c["complete"] for c in result["operator_count_checks"]),"Incomplete operator graph")
    if "ideal" in results:
        require(results["paise"]["plan"]==results["ideal"]["plan"],"Ideal altered original scheduling")
    checks={}
    for tensor in ("prompt","tokens","logits","hidden","k","v"):
        got=arrays["paise"][tensor];gpu=arrays["gpu_only"][tensor]
        ideal=arrays["ideal"][tensor] if "ideal" in arrays else got
        require(got.shape==gpu.shape==ideal.shape,f"Shape mismatch {tensor}")
        require(all(np.isfinite(x).all() for x in [got,gpu,ideal]),f"Nonfinite {tensor}")
        require(got.dtype==ideal.dtype and got.tobytes()==ideal.tobytes(),f"Ideal changed bits of {tensor}")
        if tensor in ("prompt","tokens"):
            require(np.array_equal(got,gpu),f"GPU/PIM {tensor} differs")
            checks[tensor]=dict(equal=True)
        else:
            diff=got.astype(np.float32)-gpu.astype(np.float32)
            maximum=float(np.max(np.abs(diff)))
            relative=float(np.linalg.norm(diff.ravel())/
                           max(1e-12,np.linalg.norm(gpu.astype(np.float32).ravel())))
            require(relative<=0.02 and (maximum<=0.25 or reference_proof is not None),
                    f"{tensor}: abs={maximum}, rel={relative}")
            checks[tensor]=dict(max_abs_error=maximum,relative_l2_error=relative,
                               tolerance_relative_l2=0.02,tolerance_abs=0.25,
                               strict_gpu_absolute_passed=maximum<=0.25)
    def ticks(mode,category):
        return sum(x["duration_ticks"] for x in results[mode]["timing"]["components"]
                   if x["phase"]=="decode" and x["category"]==category)
    require(ticks("paise","pim_compute")>0,"No PIM computation in PAISE")
    require(ticks("paise","dla")>0,"No runtime DLA in PAISE")
    physical_traffic={}
    for mode,result in results.items():
        components=[x for x in result["timing"]["components"]
                    if x["phase"]=="decode" and x["category"]=="transfer"]
        physical_traffic[mode]={key:sum(x.get(key,0) for x in components)
                               for key in ("read_bytes","write_bytes","calls")}
    if "ideal" in results:
        require(ticks("ideal","dla")==0,"Ideal retained runtime DLA time")
        require(results["ideal"].get("ideal_scope")==
                "runtime_gpu_dla_only_preserve_physical_transfers",
                "Legacy Ideal oracle has a different scope; rerun the current implementation")
        require(physical_traffic["ideal"]==physical_traffic["paise"],
                "Ideal altered physical transfer traffic")
        # Removing GPU delay changes DRAM refresh/alignment phase. Preserve
        # the kernel graph, but report real cycle differences instead of forcing
        # two event schedules to have the same measured latency.
        def kernel_calls(mode):
            return sum(x["calls"] for x in results[mode]["timing"]["components"]
                       if x["phase"]=="decode" and x["category"]=="pim_compute")
        require(kernel_calls("ideal")==kernel_calls("paise"),
                "Ideal altered PIM kernel calls")
    return dict(passed=True,complete_comparison="ideal" in results,
                numerical_policy="pim_fp16_reference" if reference_proof else "strict_gpu",
                pim_reference=reference_proof,
                gpu_strict_absolute_gate_passed=all(c.get("strict_gpu_absolute_passed",True) for c in checks.values()),
                ideal_bitwise_equal=True if "ideal" in results else None,checks=checks,
                seconds={n:r["timing"]["simulated_seconds"] for n,r in results.items()},
                runtime_dla_ticks={n:ticks(n,"dla") for n in roots},
                hardware=ref["hardware"]["name"],data_kind=ref["data_kind"],
                physical_transfer_traffic=physical_traffic,
                ideal_scope=results.get("ideal",{}).get("ideal_scope"),
                ideal_pim_timing_delta_ticks=(ticks("ideal","pim_compute")-
                    ticks("paise","pim_compute")) if "ideal" in results else None,
                MI100_measured=False,paths={n:str(p) for n,p in roots.items()},
                comparison_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["gpu-only","paise","ideal"]:parser.add_argument("--"+name,required=name!="ideal")
    parser.add_argument("--precheck",action="store_true",help="GPU/PAISE check before spending time on Ideal")
    parser.add_argument("--pim-reference",type=Path,help="Explicit precision-consistent exact reference; default strict GPU gate is preserved")
    parser.add_argument("--output",required=True);args=parser.parse_args()
    if not args.ideal and not args.precheck:parser.error("Full comparison requires --ideal; partial checks require --precheck")
    output=Path(args.output).resolve()
    if not output.is_relative_to(ROOT):parser.error("Keep output within PAISE")
    roots={n:Path(v).resolve() for n,v in [("gpu_only",args.gpu_only),("paise",args.paise),("ideal",args.ideal)] if v is not None}
    output.parent.mkdir(parents=True,exist_ok=True)
    try:
        result=compare(roots,args.pim_reference)
    except (ValueError,KeyError,OSError,AssertionError) as error:
        result=dict(passed=False,error=str(error),paths={n:str(p) for n,p in roots.items()})
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1
if __name__=="__main__":raise SystemExit(main())
