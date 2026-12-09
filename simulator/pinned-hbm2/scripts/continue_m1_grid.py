#!/usr/bin/env python3
"""Continue the stopped grid without rerunning completed mode/reference tasks."""
import argparse,copy,datetime,math,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_m1_batch import inside,prepare
from paise.motivation import read_json as read,dump_json as dump,sha
from validate_m1_trajectory import qualify
from run_logged import git_state

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/experiments/m1_grid_20261022.json")
    p.add_argument("--from-study",required=True);p.add_argument("--output-dir",required=True)
    p.add_argument("--allow-long",action="store_true");a=p.parse_args()
    if sys.platform!="linux" or not a.allow_long:p.error("Use the authorized Ubuntu --allow-long workflow")
    cfgpath=inside(a.config);cfg=read(cfgpath);old=inside(a.from_study);out=inside(a.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    old_s=read(old/"S/study.json")
    state=dict(status="running",conditions={},ledger=[],prior_stopped_study=str(old),
               prior_ledger=old_s["ledger"],prior_stop_retained=True,
               validation_scope="Exact PIM FP16 arithmetic and timing integrity; original GPU trajectory equivalence remains separately reported")
    plan=dict(config=cfg,config_sha256=sha(cfgpath),git=git_state(ROOT),
              continuation_from=str(old),original_launch=read(old/"launch.json"),
              preserved_figures_sha256=read(old/"grid-plan.json")["preserved_figures_sha256"],
              new_parameter_pairs=6,reused_parameter_pairs=6,remaining_new_parameter_pairs=4)
    dump(out/"grid-plan.json",plan)
    def save():state["updated_at"]=datetime.datetime.now(datetime.UTC).isoformat();dump(out/"grid-study.json",state)
    def execute(cmd,label,condition,reference=False):
        old_wall=sum(x["wall_seconds"] for x in state["prior_ledger"]) if condition=="S" else 0
        used=old_wall+sum(x.get("wall_seconds",0) for x in state["ledger"] if x["condition"]==condition)
        timeout=min(3600,math.floor(10800-used))
        if timeout<=0:raise RuntimeError("Condition budget exhausted")
        if reference:
            cmd=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","grid-"+label,"--timeout",str(timeout),"--config",str(cfgpath),"--seed","7","--",*cmd]
        else:cmd+=["--timeout",str(timeout)]
        log=out/(label+".log");rec=dict(condition=condition,label=label,argv=cmd,log=str(log),status="running",wall_seconds=0,timeout_seconds=timeout,started_utc=datetime.datetime.now(datetime.UTC).isoformat())
        state["ledger"].append(rec);save();begin=time.monotonic()
        with log.open("x") as stream:
            proc=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
        rec.update(exit_code=proc.returncode,status="complete" if proc.returncode==0 else "failed",wall_seconds=time.monotonic()-begin);save()
        if proc.returncode:raise RuntimeError("Task failed: "+label)
        print("CONTINUATION_TASK_COMPLETE",label,round(rec["wall_seconds"],2),flush=True)
        return log.read_text()
    try:
        save()
        for condition in cfg["conditions"]:
            key=condition["id"]
            if condition.get("reuse"):
                state["conditions"][key]=dict(study=str(inside(condition["study"])),reused=True,status="complete");save();continue
            params=read(inside(condition["config"]));child=out/key;child.mkdir()
            prepared=prepare(params);dump(child/"plan.json",prepared)
            cases={}
            source=old_s["cases"] if key=="S" else {}
            child_state=dict(status="running",cases=cases,scope=state["validation_scope"])
            state["conditions"][key]=dict(study=str(child),reused=False,status="running");save()
            for batch in cfg["batches"]:
                oldcase=source.get(str(batch),{})
                case={k:oldcase[k] for k in ("gpu_only","paise","reference") if k in oldcase}
                if batch==1:case={k:prepared["baseline"][k] for k in ("gpu_only","paise","reference")}
                case.update(reused=batch==1,reused_completed_attempt=bool(oldcase) and batch!=1)
                cases[str(batch)]=case;dump(child/"study.json",child_state)
                target=child/f"b{batch}";target.mkdir()
                for mode in cfg["modes"]:
                    if mode in case:continue
                    cmd=[sys.executable,str(ROOT/"scripts/run_m1.py"),"--model",params["model"],"--input-length",str(params["input_length"]),"--output-length","4","--batch-size",str(batch),"--seed","7","--hardware",params["hardware"],"--mode",mode,"--pim-kv-capacity","1024","--weights-dir",params["weights_dir"],"--output-dir",str(target),"--formal","--allow-long"]
                    if mode=="paise":cmd+=["--offload-policy","as_av"]
                    text=execute(cmd,f"{key}-b{batch}-{mode}",key);match=re.search(r"M1_OUTPUT_DIRECTORY=(.+)",text)
                    if not match:raise RuntimeError("Run directory missing")
                    case[mode]=match.group(1).strip();dump(child/"study.json",child_state)
                if "reference" not in case:
                    dest=target/"fp16-reference"
                    execute([sys.executable,str(ROOT/"tests/replay_pim_fp16.py"),"--pim-run",case["paise"],"--output-dir",str(dest)],f"{key}-b{batch}-reference",key,True)
                    case["reference"]=str(dest/"diagnosis.json");dump(child/"study.json",child_state)
                proof=qualify(case,params,batch);dump(target/"comparison.json",proof)
                case.update(comparison=str(target/"comparison.json"),validated=proof["usable_for_adaptation_plot"],
                            original_gpu_comparison_passed=proof["passed"],gpu_tokens_equal=proof["gpu_tokens_equal"])
                dump(child/"study.json",child_state)
                print("CONTINUATION_CASE_REFERENCE_CHECKED",key,batch,"ORIGINAL_GPU_GATE",proof["passed"],flush=True)
            child_state["status"]="complete";dump(child/"study.json",child_state)
            state["conditions"][key]["status"]="complete";save()
        state["status"]="complete";save()
        cmd=[sys.executable,str(ROOT/"scripts/summarize_m1_grid.py"),"--study-dir",str(out)]
        with (out/"analysis.log").open("x") as stream:proc=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        dump(out/"analysis-execution.json",dict(argv=cmd,exit_code=proc.returncode))
        if proc.returncode:raise RuntimeError("All runs retained; analysis failed; inspect analysis.log")
        return 0
    except Exception as exc:
        if state["status"]!="complete":state["status"]="stopped"
        state["failure"]=str(exc);save();print("CONTINUATION_ERROR",exc,file=sys.stderr,flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
