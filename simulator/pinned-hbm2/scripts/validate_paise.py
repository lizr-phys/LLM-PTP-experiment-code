#!/usr/bin/env python3
"""Bounded pretrained PAISE method validation; M1 scans are outside this entry."""
import argparse,datetime,json,math,subprocess,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_m1_suite import records,source_fingerprint,match,sha
PYTHON="/home/lizr/software/venvs/research-base/bin/python"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="gpt2_small",choices=["gpt2_small","llama2_7b"])
    p.add_argument("--input-length",type=int,default=3);p.add_argument("--output-length",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=1);p.add_argument("--seed",type=int,default=7)
    p.add_argument("--weights-dir")
    p.add_argument("--prompt-ids")
    p.add_argument("--pim-kv-capacity",type=int)
    p.add_argument("--hardware",default="configs/hardware/aquabolt_clock_mapping.json")
    p.add_argument("--include-ideal",action="store_true",help="AS+AV Ideal data-path regression; not an original paper arm")
    p.add_argument("--output-dir",default="results/paise-final")
    p.add_argument("--run-timeout",type=int,default=900);p.add_argument("--budget-seconds",type=int,default=1800)
    p.add_argument("--allow-long",action="store_true");a=p.parse_args()
    if not a.allow_long:p.error("Obtain explicit approval before long full-model residency tests")
    if a.model=="gpt2_small":
        a.weights_dir=a.weights_dir or "data/weights/gpt2/607a30d783dfa663caf39e06633721c8d4cfcd7e"
        a.prompt_ids=a.prompt_ids or "configs/paper/prompts/gpt2_hello_world.json"
    elif a.weights_dir:
        p.error("Llama validation currently uses deterministic full-shape weights, not a pretrained checkpoint")
    if min(a.input_length,a.output_length,a.batch_size,a.run_timeout,a.budget_seconds)<=0:p.error("Positive parameters required")
    parent=(ROOT/a.output_dir).resolve()
    if not parent.is_relative_to(ROOT):p.error("Keep evidence in PAISE")
    parent.mkdir(parents=True,exist_ok=True)
    source=source_fingerprint();binary=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
    hardware=json.loads((ROOT/a.hardware).read_text())
    state=dict(arguments=vars(a),status="running",runs={},paper_performance_reproduced=False)
    old=parent/"validation-state.json"
    if old.exists():
        history=parent/"history"/datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        history.mkdir(parents=True,exist_ok=False)
        for file in parent.glob("*.json"):shutil.copy2(file,history/file.name)
    def save():
        state["updated_at"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        state["simulation_wall_seconds"]=sum(m.get("wall_seconds",0) for _,_,m in records(parent))
        old.write_text(json.dumps(state,indent=2)+"\n")
    try:
        variants=(["gpu_only","as_av"] if a.model=="llama2_7b" else ["gpu_only","as_only","as_av"])+(["ideal"] if a.include_ideal else [])
        for variant in variants:
            mode=variant if variant in ("gpu_only","ideal") else "paise"
            policy="auto" if variant=="gpu_only" else "as_av" if variant=="ideal" else variant
            def matching(run,config):
                return (match(run,config,a,mode,hardware,source,binary) and
                    config["arguments"].get("offload_policy")==policy and
                    config["arguments"].get("weights_dir")==a.weights_dir and
                    config["arguments"].get("prompt_ids")==a.prompt_ids and
                    config["arguments"].get("pim_kv_capacity")==a.pim_kv_capacity)
            previous=records(parent)
            candidates=[run for run,c,_ in previous if matching(run,c)]
            if candidates:
                run=candidates[-1];print("PAISE_REUSE",variant,run,flush=True)
            else:
                remaining=math.floor(a.budget_seconds-sum(m.get("wall_seconds",0) for _,_,m in previous))
                if remaining<=5:raise RuntimeError("Approved stage budget exhausted")
                timeout=min(a.run_timeout,remaining-5)
                cmd=[sys.executable,str(ROOT/"scripts/run_paise.py"),"--variant",variant,
                    "--model",a.model,"--hardware",a.hardware,"--input-length",str(a.input_length),
                    "--output-length",str(a.output_length),"--batch-size",str(a.batch_size),
                    "--seed",str(a.seed),"--output-dir",str(parent),"--allow-long",
                    "--smoke" if a.input_length<=32 and a.output_length<=4 and a.batch_size==1 else "--formal",
                    "--timeout",str(timeout)]
                if a.weights_dir:cmd+=["--weights-dir",a.weights_dir]
                if a.prompt_ids:cmd+=["--prompt-ids",a.prompt_ids]
                if a.pim_kv_capacity is not None:cmd+=["--pim-kv-capacity",str(a.pim_kv_capacity)]
                if variant=="ideal":
                    cmd=[sys.executable,str(ROOT/"scripts/run_m1.py"),"--mode","ideal",
                         "--offload-policy","as_av",*cmd[4:]]
                print("PAISE_RUN",variant,"timeout",timeout,flush=True)
                proc=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
                print(proc.stdout,flush=True)
                if proc.returncode:raise RuntimeError(f"{variant} exited {proc.returncode}; "+proc.stderr[-1200:])
                candidates=[run for run,c,_ in records(parent) if matching(run,c)]
                if not candidates:raise RuntimeError("No complete matching run")
                run=candidates[-1]
            state["runs"][variant]=str(run.relative_to(ROOT));save()
            if variant not in ("gpu_only","ideal") and a.model=="gpt2_small":
                cmd=[PYTHON,str(ROOT/"scripts/compare_paise.py"),"--gpu-only",state["runs"]["gpu_only"],
                     "--as-only",state["runs"]["as_only"],"--output",str(parent/"comparison.json")]
                if variant=="as_av":cmd+=["--as-av",state["runs"]["as_av"]]
                checked=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
                (parent/("comparison-"+variant+".log")).write_text(checked.stdout+checked.stderr)
                if checked.returncode:raise RuntimeError("Numerical comparison failed; see comparison.json")
            if variant=="as_av" and a.model=="llama2_7b":
                cmd=[PYTHON,str(ROOT/"scripts/compare_m1.py"),"--gpu-only",state["runs"]["gpu_only"],
                     "--paise",state["runs"]["as_av"],"--precheck","--output",str(parent/"comparison.json")]
                checked=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
                (parent/"comparison-as_av.log").write_text(checked.stdout+checked.stderr)
                if checked.returncode:raise RuntimeError("Llama numerical comparison failed; see comparison.json")
                from compare_paise import clocks
                state.setdefault("clocks",{})["as_av"]=clocks(ROOT/state["runs"]["as_av"])
                save()
            if variant=="ideal":
                cmd=[PYTHON,str(ROOT/"scripts/compare_m1.py"),
                     "--gpu-only",state["runs"]["gpu_only"],"--paise",state["runs"]["as_av"],
                     "--ideal",state["runs"]["ideal"],"--output",str(parent/"ideal-comparison.json")]
                checked=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
                (parent/"comparison-ideal.log").write_text(checked.stdout+checked.stderr)
                if checked.returncode:raise RuntimeError("Ideal comparison failed; see ideal-comparison.json")
        state["status"]="functional_passed";save();return 0
    except (RuntimeError,ValueError,OSError,KeyError) as error:
        state["status"]="failed";state["error"]=str(error);save()
        print("PAISE_VALIDATION_ERROR",error,file=sys.stderr,flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
