#!/usr/bin/env python3
"""M1-only batch extension: reuse the retained V1 case and existing validated runners."""
import argparse,datetime,math,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from paise.motivation import read_json as read,dump_json as dump,sha,m1_measure
from paise.model import SPECS
from paise.hardware import Hardware
from paise.layout import Layout,ColumnSequentialLayout
from paise.paper import attention_experiment_plan
from paise.pretrained import GPT2_SHA256
from compare_m1 import compare,CORE
from compare_paise import clocks
from run_logged import git_state

def inside(name):
    p=(ROOT/name).resolve()
    if not p.is_relative_to(ROOT):raise ValueError("Outside PAISE: "+str(name))
    return p

def model_weights_match(result,cfg):
    if result["model"]!=SPECS[cfg["model"]].as_dict():return False
    if cfg["model"]=="gpt2_small":return result["weights_sha256"]==GPT2_SHA256
    return (cfg["model"]=="llama2_7b" and result["weights_sha256"] is None and
            result["data_kind"]=="deterministic_untrained_full_shape" and
            result["weight_generation"]=="quantile16")

def audit(case,cfg,batch):
    roots={m:inside(case[m]) for m in cfg["modes"]}
    proof=compare(roots,inside(case["reference"]))
    for mode,path in roots.items():
        r=read(path/"result.json")
        for key,want in [("batch",batch),("seed",cfg["seed"]),("input_length",cfg["input_length"]),
                         ("output_length",cfg["output_length"]),("pim_kv_capacity",cfg["pim_kv_capacity"])]:
            if r[key]!=want:raise ValueError("Workload mismatch: "+key)
        if r["model"]!=SPECS[cfg["model"]].as_dict() or r["hardware"]!=Hardware(inside(cfg["hardware"])).data:
            raise ValueError("Model/hardware changed")
        if not model_weights_match(r,cfg):raise ValueError("Pinned model/weight provenance required")
        v=read(path/"versions.json")
        for name,digest in v["inputs"].items():
            if name.startswith(CORE) and sha(ROOT/name)!=digest:raise ValueError("Core source changed: "+name)
        m1_measure(path)
    r=read(roots["paise"]/"result.json")
    if r["offload_policy"]!="as_av" or any(
        row["attention_scores"]!="pim" or row["attention_values"]!="pim" or
        any(v!="gpu" for k,v in row.items() if not k.startswith("attention_"))
        for row in r["plan"]["plan"].values()):raise ValueError("Fixed AS+AV required")
    proof["clock"]=clocks(roots["paise"])
    if proof["clock"]["backend_cycles"]!=proof["clock"]["gem5_cycles"]:raise ValueError("Clock divergence")
    proof["artifacts_sha256"]={str(path/name):sha(path/name) for path in roots.values()
        for name in ("result.json","config.json","versions.json","execution.json","numerical.npz","operators.csv","tokens.csv")}
    proof["reference_sha256"]=sha(inside(case["reference"]))
    return proof

def prepare(cfg):
    h=Hardware(inside(cfg["hardware"]));s=SPECS[cfg["model"]]
    if cfg["batches"]!=[2,4,8] or cfg["modes"]!=["gpu_only","paise"]:raise ValueError("Only the authorized batch/two-mode scope")
    gate=read(ROOT/"reports/integration-current.json");binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
    if not gate["resident_nonuniform_gemv_passed"] or sha(binary)!=gate["gem5_sha256"]:raise ValueError("Integration/binary changed")
    for name,digest in gate["bridge_sha256"].items():
        if sha(ROOT/name)!=digest:raise ValueError("Bridge changed: "+name)
    if sha(inside(cfg["weights_dir"])/"model.safetensors")!=GPT2_SHA256:raise ValueError("Weights changed")
    old=read(inside(cfg["baseline_report"]))["source_cases"][cfg["baseline_case"]]
    baseline={k:old[k] for k in ("gpu_only","paise","reference")}
    proof=audit(baseline,cfg,1);geometry=[]
    for batch in [1,*cfg["batches"]]:
        ls={"attention_scores":Layout(batch*s.heads,cfg["pim_kv_capacity"],s.head_dim,h.pim["channels"],4),
            "attention_values":ColumnSequentialLayout(batch*s.heads,s.head_dim,cfg["pim_kv_capacity"],h.pim["channels"],1)}
        plan=attention_experiment_plan(s,h,ls,cfg["offload_policy"])
        geometry.append(dict(batch=batch,allocated_rows=plan["allocated_rows"],available_rows=h.pim["data_rows"],
            resident_bytes=s.layers*sum(l.physical_bytes for l in ls.values()),
            layouts={k:dict(logical=[l.matrices,l.rows,l.cols],physical=[l.physical_rows,l.physical_cols],
                span_rows=l.span_rows) for k,l in ls.items()}))
        del ls
    hashes={str(p.relative_to(ROOT)):sha(p) for folder in ("src","scripts","configs","tests")
        for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix in (".py",".json",".ini",".h",".hh",".cpp",".c")}
    return dict(config=cfg,source_sha256=hashes,gem5_sha256=sha(binary),git=git_state(ROOT),
        geometry=geometry,baseline=baseline,baseline_proof=proof,baseline_reused=True,prepare_has_no_simulation=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/experiments/m1_batch_20261022.json")
    p.add_argument("--output-dir",required=True);p.add_argument("--plan-only",action="store_true")
    p.add_argument("--allow-long",action="store_true");a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    cfgpath=inside(a.config);cfg=read(cfgpath);out=inside(a.output_dir);plan=prepare(cfg)
    plan["config_sha256"]=sha(cfgpath);out.mkdir(parents=True,exist_ok=True)
    if (out/"plan.json").exists():
        old=read(out/"plan.json")
        if any(old[k]!=plan[k] for k in ("config_sha256","source_sha256","gem5_sha256")):
            raise ValueError("Source/config changed; preserve this study and use a new directory")
        plan=old
    else:dump(out/"plan.json",plan)
    if a.plan_only:
        print("PREPARED_NOT_SIMULATED",plan["geometry"]);return 0
    if not a.allow_long:p.error("Use --allow-long for this authorized bounded campaign")
    statepath=out/"study.json"
    state=read(statepath) if statepath.exists() else dict(status="prepared",
        cases={"1":dict(**plan["baseline"],reused=True)},ledger=[],limits=cfg["limits"],scope=cfg["scope"])
    def save():
        state["updated_at"]=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
        state["consumed_wall_seconds"]=sum(r["wall_seconds"] for r in state["ledger"]);dump(statepath,state)
    def execute(cmd,label,reference=False):
        remaining=math.floor(cfg["limits"]["total_seconds"]-sum(r["wall_seconds"] for r in state["ledger"]))
        timeout=min(cfg["limits"]["per_run_seconds"],remaining)
        if timeout<=0:raise RuntimeError("Campaign budget exhausted")
        if reference:cmd=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","batch-"+label,
            "--timeout",str(timeout),"--config",str(cfgpath),"--seed",str(cfg["seed"]),"--",*cmd]
        else:cmd+=["--timeout",str(timeout)]
        log=out/(label+".log");record=dict(label=label,argv=cmd,log=str(log),
            timeout_seconds=timeout,wall_seconds=0,status="running")
        state["ledger"].append(record);save();begin=time.monotonic()
        try:
            with log.open("x") as stream:
                proc=subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
            record.update(exit_code=proc.returncode,status="completed" if proc.returncode==0 else "failed")
        finally:record["wall_seconds"]=time.monotonic()-begin;save()
        if proc.returncode:raise RuntimeError("Stopped on failure: "+label+"; "+str(log))
        print("BATCH_COMPLETED",label,round(record["wall_seconds"],2),flush=True)
        return log.read_text()
    try:
        if state["status"]=="stopped":raise RuntimeError("Prior failure retained; inspect before retry")
        state["status"]="running";save()
        for batch in [1,*cfg["batches"]]:
            case=state["cases"].setdefault(str(batch),dict(reused=False))
            if batch!=1:
                for mode in cfg["modes"]:
                    if mode in case:continue
                    cmd=[sys.executable,str(ROOT/"scripts/run_m1.py"),"--model",cfg["model"],
                        "--input-length",str(cfg["input_length"]),"--output-length",str(cfg["output_length"]),
                        "--batch-size",str(batch),"--seed",str(cfg["seed"]),"--hardware",cfg["hardware"],
                        "--mode",mode,"--pim-kv-capacity",str(cfg["pim_kv_capacity"]),
                        "--weights-dir",cfg["weights_dir"],"--output-dir",str(out/f"b{batch}"),"--formal","--allow-long"]
                    if mode=="paise":cmd+=["--offload-policy",cfg["offload_policy"]]
                    text=execute(cmd,f"b{batch}-{mode}");match=re.search(r"M1_OUTPUT_DIRECTORY=(.+)",text)
                    if not match:raise RuntimeError("Missing run directory")
                    case[mode]=match.group(1).strip();save()
                if "reference" not in case:
                    target=out/f"b{batch}"/"fp16-reference"
                    execute([sys.executable,str(ROOT/"tests/replay_pim_fp16.py"),"--pim-run",case["paise"],
                        "--output-dir",str(target)],f"b{batch}-reference",True)
                    case["reference"]=str(target/"diagnosis.json");save()
            proof=audit(case,cfg,batch);target=out/f"b{batch}";target.mkdir(exist_ok=True)
            dump(target/"comparison.json",proof);case.update(comparison=str(target/"comparison.json"),validated=True);save()
            print("BATCH_VALIDATED",batch,flush=True)
        state["status"]="complete";save();return 0
    except Exception as exc:
        state.update(status="stopped",failure=str(exc));save();print("BATCH_STOPPED",exc,file=sys.stderr,flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
