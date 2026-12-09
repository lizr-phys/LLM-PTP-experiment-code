#!/usr/bin/env python3
"""Bounded, resumable M1 grid. Reuse only complete runs with matching physics sources."""
import argparse,csv,datetime,hashlib,json,math,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CORE=("src/paise/","src/pim/","configs/hardware/","configs/models/","configs/gem5/")
PYTHON="/home/lizr/software/venvs/research-base/bin/python"
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def records(parent):
    result=[]
    for path in sorted(parent.glob("*/config.json")):
        run=path.parent
        if not (run/"runner.log").exists():continue
        lines=(run/"runner.log").read_text().splitlines()
        logs=[Path(s.split("=",1)[1]) for s in lines if s.startswith("RUN_DIRECTORY=")]
        if not logs:raise RuntimeError("Missing bounded logger record: "+str(run))
        log=logs[-1]
        if not log.resolve().is_relative_to(ROOT):raise RuntimeError("Log outside PAISE")
        meta=read(log/"metadata.json")
        if meta.get("exit_code") is None:raise RuntimeError("Run active or interrupted; inspect "+str(log))
        result.append((run,read(path),meta))
    return result
def source_fingerprint():
    return {str(p.relative_to(ROOT)):sha(p)
            for folder in ["src","configs"] for p in (ROOT/folder).rglob("*")
            if p.is_file() and p.suffix in (".py",".c",".cpp",".h",".hh",".json",".ini")
            and str(p.relative_to(ROOT)).startswith(CORE)}
def match(run,config,args,mode,hardware,source,binary):
    expected=dict(model=args.model,input_length=args.input_length,output_length=args.output_length,
                  batch_size=args.batch_size,seed=args.seed,mode=mode)
    if any(config["arguments"].get(k)!=v for k,v in expected.items()):return False
    if config["hardware"]!=hardware:return False
    recorded=config["arguments"]
    for key in ("weights_dir","prompt_ids"):
        if not hasattr(args,key):continue
        wanted=getattr(args,key);found=recorded.get(key)
        if bool(wanted)!=bool(found):return False
        if wanted and (ROOT/wanted).resolve()!=(ROOT/found).resolve():return False
    if hasattr(args,"pim_kv_capacity") and recorded.get("pim_kv_capacity")!=args.pim_kv_capacity:return False
    if hasattr(args,"offload_policy"):
        policy="auto" if mode=="gpu_only" else args.offload_policy
        if recorded.get("offload_policy","auto")!=policy:return False
    execution=read(run/"execution.json") if (run/"execution.json").exists() else {}
    if not execution.get("completed") or execution.get("exit_code")!=0:return False
    version=read(run/"versions.json")
    if getattr(args,"weights_dir",None):
        weight=ROOT/args.weights_dir/"model.safetensors"
        if version.get("weights",{}).get("sha256")!=sha(weight):return False
    if getattr(args,"prompt_ids",None):
        if version.get("prompt_sha256")!=sha(ROOT/args.prompt_ids):return False
    return (version["gem5_sha256"]==binary and
            {k:v for k,v in version["inputs"].items() if k.startswith(CORE)}==source)
def metrics(run):
    result=read(run/"result.json")
    with (run/"operators.csv").open() as f:ops=list(csv.DictReader(f))
    parts=result["timing"]["components"]
    def sum_part(phase,category,key):
        return sum(x.get(key,0) for x in parts if x["phase"]==phase and x["category"]==category)
    row=dict(model=result["model"]["name"],mode=result["mode"],hardware=result["hardware"]["name"],
        input_length=result["input_length"],output_length=result["output_length"],
        batch=result["batch"],seed=result["seed"],
        decode_ticks=result["timing"]["simulated_ticks"],
        decode_ms=result["timing"]["simulated_seconds"]*1000,
        initialization_dla_ticks=sum_part("initialization","dla","duration_ticks"),
        initialization_dla_read_bytes=sum_part("initialization","dla","read_bytes"),
        initialization_dla_write_bytes=sum_part("initialization","dla","write_bytes"),
        runtime_dla_read_bytes=sum_part("decode","dla","read_bytes"),
        runtime_dla_write_bytes=sum_part("decode","dla","write_bytes"),
        pim_input_upload_bytes=sum(int(x.get("input_upload_bytes") or 0) for x in ops if x["phase"]=="decode"),
        directory=str(run.relative_to(ROOT)))
    for category in ["dla","kv_update","gpu_compute","pim_compute","transfer","sync"]:
        row[category+"_ticks"]=sum_part("decode",category,"duration_ticks")
        row[category+"_calls"]=sum_part("decode",category,"calls")
        row[category+"_read_bytes"]=sum_part("decode",category,"read_bytes")
        row[category+"_write_bytes"]=sum_part("decode",category,"write_bytes")
    if sum(row[c+"_ticks"] for c in ["dla","kv_update","gpu_compute","pim_compute","transfer","sync"])!=row["decode_ticks"]:
        raise RuntimeError("Exclusive component accounting failed")
    kv=[e for e in ops if e["phase"]=="decode" and e["name"].startswith(("kv.k.","kv.v."))]
    row["canonical_kv_update_ticks"]=row["kv_update_ticks"]
    row["pim_kv_update_ticks"]=sum(int(e["duration_ticks"]) for e in kv)
    row["complete_kv_update_ticks"]=row["canonical_kv_update_ticks"]+row["pim_kv_update_ticks"]
    row["pim_kv_layout_update_calls"]=sum(e["name"].endswith(".index") for e in kv)
    row["pim_kv_logical_new_bytes"]=sum(int(e.get("read_bytes") or 0) for e in kv if e["name"].endswith(".index"))
    for category in ["dla","transfer"]:
        for direction in ["read_bytes","write_bytes"]:
            row["pim_kv_"+category+"_"+direction]=sum(int(e.get(direction) or 0) for e in kv if e["category"]==category)
    # Trace totals include quantized/cache traffic, including KV merge rows.
    # Ideal retains this reference workload but charges no runtime GPU DLA.
    for phase,label in (("initialization","initialization"),("decode","runtime")):
        traces=[json.loads(e["gpu_trace_json"]) for e in ops
                if e["phase"]==phase and e["category"]=="dla" and e.get("gpu_trace_json")]
        for direction in ("read_bytes","write_bytes"):
            value=sum(int(e.get("hbm_"+direction,0)) for e in traces)
            row[label+"_dla_reference_hbm_"+direction]=value
            row[label+"_dla_charged_hbm_"+direction]=0 if phase=="decode" and result["mode"]=="ideal" else value
    row["runtime_dla_fraction"]=row["dla_ticks"]/max(1,row["decode_ticks"])
    row["offloaded_calls_per_token"]=sum(v=="pim" for layer in result["plan"]["plan"].values() for v in layer.values())
    return row
def ensure_precision_reference(parent, run, args):
    from compare_m1 import validate_pim_reference
    steps=args.output_length
    for path in sorted(parent.glob("*-pim-reference/reference/diagnosis.json")):
        try:
            validate_pim_reference(path,run,steps)
            print("SUITE_REUSE_PIM_REFERENCE",path,flush=True)
            return path
        except (ValueError,KeyError,OSError):
            pass
    consumed=sum(m.get("wall_seconds",0) for _,_,m in records(parent))
    remaining=math.floor(args.budget_seconds-consumed)
    if remaining<=5:raise RuntimeError("Approved budget exhausted before PIM precision reference")
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    folder=parent/(stamp+"-pim-reference")
    folder.mkdir()
    config=read(run/"config.json")
    config["arguments"]["mode"]="pim_reference"
    config["reference_of"]=str(run)
    (folder/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    command=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label",
        "m1-"+args.model+"-pim-reference","--timeout",str(min(args.run_timeout,remaining-5)),
        "--seed",str(args.seed),"--config",str(folder/"config.json"),"--",
        PYTHON,str(ROOT/"tests/replay_pim_fp16.py"),"--pim-run",str(run),
        "--output-dir",str(folder/"reference")]
    import os
    print("SUITE_RUN_PIM_REFERENCE",folder,flush=True)
    with (folder/"runner.log").open("w") as log:
        process=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),
                               stdout=log,stderr=subprocess.STDOUT)
    if process.returncode:raise RuntimeError("PIM reference failed or timed out: "+str(folder))
    path=folder/"reference/diagnosis.json"
    validate_pim_reference(path,run,steps)
    return path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["gpt2_small","llama2_7b"],default="gpt2_small")
    p.add_argument("--input-length",type=int,default=3);p.add_argument("--output-length",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=1);p.add_argument("--seed",type=int,default=7)
    p.add_argument("--weights-dir");p.add_argument("--prompt-ids")
    p.add_argument("--numerical-policy",choices=["strict_gpu","pim_fp16_reference"],default="strict_gpu")
    p.add_argument("--pim-kv-capacity",type=int)
    p.add_argument("--offload-policy",choices=["auto","as_only","as_av"],default="auto")
    p.add_argument("--hardware",nargs="+",default=["configs/hardware/baseline.json","configs/hardware/half_bandwidth.json"])
    p.add_argument("--output-dir",default="results/m1-e2e")
    p.add_argument("--run-timeout",type=int,default=900);p.add_argument("--budget-seconds",type=int,default=3600)
    p.add_argument("--allow-long",action="store_true");args=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    if not args.allow_long:p.error("Obtain confirmation before --allow-long")
    if min(args.run_timeout,args.budget_seconds,args.input_length,args.output_length,args.batch_size)<=0:p.error("Positive parameters required")
    parent=(ROOT/args.output_dir).resolve()
    if not parent.is_relative_to(ROOT):p.error("Keep results inside PAISE")
    parent.mkdir(parents=True,exist_ok=True);source=source_fingerprint();resolved={};rows=[]
    gate=read(ROOT/"reports/integration-current.json")
    if not gate.get("integrated_nonzero_gemv_passed") or not gate.get("resident_nonuniform_gemv_passed"):
        p.error("SE and nonuniform resident GEMV gates not satisfied; run validate_integration.py")
    binary=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
    if binary!=gate["gem5_sha256"]:p.error("Binary changed after integration gate")
    if any(sha(ROOT/k)!=v for k,v in gate["bridge_sha256"].items()):p.error("Bridge source changed after integration gate")
    # Preserve superseded diagnostic status and comparison failures before retry.
    history=parent/"history"/datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    previous_reports=[parent/"suite-state.json",parent/"summary.csv",parent/"partial_summary.csv",
                      *parent.glob("precheck-*"),*parent.glob("comparison-*")]
    if any(f.is_file() for f in previous_reports):
        history.mkdir(parents=True,exist_ok=False)
        for f in previous_reports:
            if f.is_file():shutil.copy2(f,history/f.name)
    state=dict(arguments=vars(args),status="running",runs={},comparisons={},numerical_references={})
    def save():
        state["updated_at"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            state["simulation_wall_seconds_consumed"]=sum(m.get("wall_seconds",0) for _,_,m in records(parent))
        except RuntimeError as error:
            state["simulation_wall_seconds_consumed"]=None;state["budget_record_error"]=str(error)
        (parent/"suite-state.json").write_text(json.dumps(state,indent=2)+"\n")
    try:
        for hardware_path in args.hardware:
            hardware_file=(ROOT/hardware_path).resolve()
            if not hardware_file.is_relative_to(ROOT):raise RuntimeError("Hardware outside PAISE")
            hardware=read(hardware_file);name=hardware["name"];resolved[name]={};reference=None
            for mode in ["gpu_only","paise","ideal"]:
                previous=records(parent)
                candidates=[run for run,config,_ in previous if match(run,config,args,mode,hardware,source,binary)]
                if candidates:
                    run=candidates[-1];print("SUITE_REUSE",name,mode,run,flush=True)
                else:
                    consumed=sum(meta.get("wall_seconds",0) for _,_,meta in previous)
                    remaining=math.floor(args.budget_seconds-consumed)
                    if remaining<=5:raise RuntimeError("Approved simulation budget exhausted")
                    timeout=min(args.run_timeout,remaining-5)
                    command=[sys.executable,str(ROOT/"scripts/run_m1.py"),"--model",args.model,
                        "--input-length",str(args.input_length),"--output-length",str(args.output_length),
                        "--batch-size",str(args.batch_size),"--seed",str(args.seed),"--mode",mode,
                        "--hardware",str(hardware_file),"--output-dir",str(parent),
                        "--smoke" if args.batch_size==1 and args.input_length<=32 and args.output_length<=4 else "--formal",
                        "--allow-long","--timeout",str(timeout)]
                    command+=["--offload-policy","auto" if mode=="gpu_only" else args.offload_policy]
                    if args.pim_kv_capacity is not None:command+=["--pim-kv-capacity",str(args.pim_kv_capacity)]
                    if args.weights_dir:command+=["--weights-dir",args.weights_dir]
                    if args.prompt_ids:command+=["--prompt-ids",args.prompt_ids]
                    print("SUITE_RUN",name,mode,"timeout",timeout,flush=True)
                    process=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
                    print(process.stdout,flush=True)
                    if process.returncode:raise RuntimeError(f"{name}/{mode} exited {process.returncode}; "+("timeout" if process.returncode==124 else "execution error")+"; see printed run directory. "+process.stderr[-1500:])
                    candidates=[r for r,c,_ in records(parent) if match(r,c,args,mode,hardware,source,binary)]
                    if not candidates:raise RuntimeError("New run missing completed matching evidence")
                    run=candidates[-1]
                resolved[name][mode]=run
                state["runs"].setdefault(name,{})[mode]=str(run.relative_to(ROOT));save()
                if mode=="paise":
                    if args.numerical_policy=="pim_fp16_reference":
                        reference=ensure_precision_reference(parent,run,args)
                        state["numerical_references"][name]=str(reference.relative_to(ROOT));save()
                    precheck=parent/("precheck-"+name+".json")
                    command=[PYTHON,str(ROOT/"scripts/compare_m1.py"),"--gpu-only",str(resolved[name]["gpu_only"]),
                             "--paise",str(run),"--precheck","--output",str(precheck)]
                    if reference is not None:command+=["--pim-reference",str(reference)]
                    checked=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
                    (parent/("precheck-"+name+".log")).write_text(checked.stdout+checked.stderr)
                    if checked.returncode:raise RuntimeError("GPU/PAISE precheck failed: "+str(precheck))
            output=parent/("comparison-"+name+".json")
            command=[PYTHON,str(ROOT/"scripts/compare_m1.py"),"--gpu-only",str(resolved[name]["gpu_only"]),
                     "--paise",str(resolved[name]["paise"]),"--ideal",str(resolved[name]["ideal"]),"--output",str(output)]
            if reference is not None:command+=["--pim-reference",str(reference)]
            process=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
            (parent/("comparison-"+name+".log")).write_text(process.stdout+process.stderr)
            if process.returncode:raise RuntimeError("Numerical comparison failed: "+str(output))
            state["comparisons"][name]=str(output.relative_to(ROOT));save()
            rows.extend(metrics(run) for run in resolved[name].values())
            with (parent/"partial_summary.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        with (parent/"summary.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        plot=[sys.executable,str(ROOT/"scripts/plot_results.py"),"--m1-runs",
              *[str(run) for runs in resolved.values() for run in runs.values()],
              "--output-dir",str(parent/"plots")]
        subprocess.run(plot,cwd=ROOT,check=True)
        state["status"]="passed"
    except (RuntimeError,OSError,KeyError,subprocess.CalledProcessError) as error:
        state["status"]="failed";state["error"]=str(error);print("SUITE_FAILED",error,flush=True)
    save();print("SUITE_STATE",parent/"suite-state.json",flush=True)
    return 0 if state["status"]=="passed" else 1
if __name__=="__main__":raise SystemExit(main())
