#!/usr/bin/env python3
"""Bounded M1/M2/M3 motivation campaign. Never installs software or changes hardware."""
import argparse,datetime,json,math,os,re,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from paise.motivation import read_json,dump_json,sha,m1_measure,write_csv
from run_logged import git_state

def inside(value):
    path=(ROOT/value).resolve()
    if not path.is_relative_to(ROOT):raise ValueError("Stay inside PAISE: "+str(value))
    return path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/experiments/motivation.json")
    p.add_argument("--stage",choices=["m1","m2","m3","all"],default="all")
    p.add_argument("--case",action="append",help="Exact case ID; repeat to select several")
    p.add_argument("--output-dir",required=True)
    p.add_argument("--plan-only",action="store_true");p.add_argument("--allow-long",action="store_true")
    p.add_argument("--run-timeout",type=int,default=1800);p.add_argument("--budget-seconds",type=int,default=7200)
    a=p.parse_args()
    if sys.platform!="linux":p.error("All experiments run on Ubuntu")
    if min(a.run_timeout,a.budget_seconds)<=0:p.error("Positive runtime budgets required")
    cfgpath=inside(a.config);cfg=read_json(cfgpath);out=inside(a.output_dir)
    cases=[c for c in cfg["m1"]["cases"] if not a.case or c["id"] in a.case]
    if not cases or (a.case and set(a.case)-{c["id"] for c in cases}):p.error("Unknown/empty case selection")
    # Validate real software, hardware, sources and shapes before simulation.
    from paise.hardware import Hardware
    from paise.model import SPECS
    from paise.layout import Layout,ColumnSequentialLayout
    gate=read_json(ROOT/"reports/integration-current.json")
    binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
    if sha(binary)!=gate["gem5_sha256"] or not gate["resident_nonuniform_gemv_passed"]:
        raise ValueError("Existing integration gate/binary mismatch")
    for name,digest in gate["bridge_sha256"].items():
        if sha(ROOT/name)!=digest:raise ValueError("Integration bridge changed: "+name)
    geometry=[]
    for case in cfg["m1"]["cases"]:
        spec=SPECS[case["model"]];hw=Hardware(inside(case["hardware"]))
        if case["input_length"]+case["output_length"]-1>spec.max_sequence:raise ValueError("Model sequence overflow")
        if case["pim_kv_capacity"]!=spec.max_sequence:raise ValueError("Keep full KV reservation")
        layouts=[Layout(cfg["batch_size"]*spec.heads,spec.max_sequence,spec.head_dim,hw.pim["channels"],4),
                 ColumnSequentialLayout(cfg["batch_size"]*spec.heads,spec.head_dim,spec.max_sequence,hw.pim["channels"],1)]
        rows=spec.layers*sum(layout.span_rows for layout in layouts)
        if rows>hw.pim["data_rows"]:raise ValueError("Candidate attention set exceeds capacity")
        geometry.append(dict(case=case["id"],full_layers=spec.layers,allocated_rows=rows,
            resident_bytes=spec.layers*sum(layout.physical_bytes for layout in layouts)))
        del layouts
        if case.get("weights_dir"):
            from paise.pretrained import GPT2_SHA256
            if sha(inside(case["weights_dir"])/"model.safetensors")!=GPT2_SHA256:raise ValueError("GPT2 checkpoint mismatch")
    source_hashes={str(path.relative_to(ROOT)):sha(path)
        for folder in ("src","scripts","configs","tests") for path in (ROOT/folder).rglob("*")
        if path.is_file() and path.suffix in (".py",".json",".ini",".h",".cpp")}
    plan=dict(config=cfg,config_sha256=sha(cfgpath),geometry=geometry,
              source_sha256=source_hashes,gem5_sha256=sha(binary),git=git_state(ROOT))
    out.mkdir(parents=True,exist_ok=True)
    planpath=out/"plan.json"
    if planpath.exists():
        old=read_json(planpath)
        if any(old[key]!=plan[key] for key in ("config_sha256","source_sha256","gem5_sha256")):
            raise ValueError("Source/config changed; preserve previous study and use a new output directory")
    else:dump_json(planpath,plan)
    if a.plan_only:
        print("MOTIVATION_PREPARED",out)
        print(json.dumps(dict(cases=[c["id"] for c in cases],geometry=geometry,
                             timing_results_available=False),indent=2));return 0
    if not a.allow_long:p.error("Use --plan-only first; long simulations require approved limits and --allow-long")
    statepath=out/"study.json"
    state=read_json(statepath) if statepath.exists() else dict(status="prepared",cases={},ledger=[])
    state["status"]="running";state["limits"]=dict(per_run_seconds=a.run_timeout,total_seconds=a.budget_seconds)
    def save():
        state["updated_at"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
        state["consumed_wall_seconds"]=sum(row.get("wall_seconds",0) for row in state["ledger"])
        dump_json(statepath,state)
    def execute(command,label,logged=False):
        remaining=math.floor(a.budget_seconds-sum(row.get("wall_seconds",0) for row in state["ledger"]))
        if remaining<=0:raise RuntimeError("Shared budget exhausted")
        timeout=min(a.run_timeout,remaining)
        log=out/(label+".log")
        if logged:
            command=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","mot-"+label,
                "--timeout",str(timeout),"--config",str(cfgpath),"--seed",str(cfg["seed"]),"--",*command]
        else:
            # run_m1 owns the process-group watchdog for the actual gem5 child.
            command+=["--timeout",str(timeout)]
        record=dict(label=label,argv=command,timeout_seconds=timeout,log=str(log),status="running",wall_seconds=0.0)
        state["ledger"].append(record);save()
        begin=time.monotonic()
        try:
            with log.open("w") as stream:
                proc=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                    env={**os.environ,"OPENBLAS_NUM_THREADS":"1"})
            record.update(exit_code=proc.returncode,status="completed" if proc.returncode==0 else "failed")
        finally:
            record["wall_seconds"]=time.monotonic()-begin;save()
        if proc.returncode:raise RuntimeError("Stopped on first failure: "+label+"; inspect "+str(log))
        print("COMPLETED",label,"wall_seconds",round(record["wall_seconds"],2),flush=True)
        return log.read_text()
    def python_job(script,arguments,label):
        directory="tests" if script=="replay_pim_fp16.py" else "scripts"
        path=ROOT/directory/script
        if not path.is_file():raise FileNotFoundError(path)
        return execute([sys.executable,str(path),*arguments],label,logged=True)
    def worker(arguments,directory,label):
        directory.mkdir(parents=True,exist_ok=False)
        command=[str(binary),"--outdir="+str(directory/"m5out"),str(ROOT/"configs/gem5/motivation.py"),
                 "--root-dir",str(ROOT),"--output-dir",str(directory),*arguments]
        return execute(command,label,logged=True)
    try:
        save()
        if a.stage in ("m1","all"):
            for case in cases:
                ident=case["id"];cs=state["cases"].setdefault(ident,{})
                for mode in cfg["m1"]["modes"]:
                    if cs.get(mode) and (Path(cs[mode])/"result.json").exists():continue
                    command=[sys.executable,str(ROOT/"scripts/run_m1.py"),"--model",case["model"],
                        "--input-length",str(case["input_length"]),"--output-length",str(case["output_length"]),
                        "--batch-size",str(cfg["batch_size"]),"--seed",str(cfg["seed"]),
                        "--hardware",case["hardware"],"--mode",mode,"--pim-kv-capacity",str(case["pim_kv_capacity"]),
                        "--output-dir",str(out/ident),"--formal","--allow-long"]
                    if mode=="paise":
                        command+=["--offload-policy","as_av","--capture-contexts",
                                  ",".join(map(str,case["capture_contexts"]))]
                    if case.get("weights_dir"):command+=["--weights-dir",case["weights_dir"]]
                    text=execute(command,ident+"-"+mode)
                    match=re.search(r"M1_OUTPUT_DIRECTORY=(.+)",text)
                    if not match:raise RuntimeError("Run directory not recorded")
                    cs[mode]=match.group(1).strip();save()
                reference=out/ident/"fp16-reference"
                if not cs.get("reference"):
                    python_job("replay_pim_fp16.py",["--pim-run",cs["paise"],"--output-dir",str(reference)],
                               ident+"-reference")
                    cs["reference"]=str(reference/"diagnosis.json");save()
                if not cs.get("comparison"):
                    comparison=out/ident/"comparison.json"
                    python_job("compare_m1.py",["--gpu-only",cs["gpu_only"],"--paise",cs["paise"],
                        "--precheck","--pim-reference",cs["reference"],"--output",str(comparison)],
                        ident+"-compare")
                    cs["comparison"]=str(comparison);save()
                if not cs.get("m1"):
                    target=out/ident/"m1-analysis"
                    python_job("analyze_m1.py",["--run",cs["paise"],"--output-dir",str(target)],ident+"-m1")
                    cs["m1"]=str(target);save()
        if a.stage in ("m2","all"):
            for case in cases:
                ident=case["id"];cs=state["cases"].get(ident,{})
                if not cs.get("comparison"):raise ValueError("M1 numerical comparison required: "+ident)
                if not cs.get("profile"):
                    target=out/ident/"static-profile"
                    worker(["--task","profile","--model",case["model"],"--hardware",str(inside(case["hardware"])),
                            "--input-length",str(case["input_length"]),"--batch-size",str(cfg["batch_size"])],
                           target,ident+"-profile")
                    cs["profile"]=str(target/"profile.json");save()
                if not cs.get("m2"):
                    target=out/ident/"m2-analysis"
                    python_job("analyze_m2.py",["--run",cs["paise"],"--profile",cs["profile"],
                        "--hardware",case["hardware"],"--output-dir",str(target)],ident+"-m2")
                    cs["m2"]=str(target);save()
        if a.stage in ("m3","all"):
            ids=[cfg["m3"]["gpt2_case"],cfg["m3"]["llama_case"]]
            selected_ids={case["id"] for case in cases}
            for ident in ids:
                if ident not in selected_ids:continue
                cs=state["cases"].get(ident,{})
                if not cs.get("comparison"):raise ValueError("M1 numerical comparison required: "+ident)
                case=next(c for c in cases if c["id"]==ident)
                llama=case["model"]=="llama2_7b"
                contexts=cfg["m3"]["contexts_llama" if llama else "contexts_gpt2"]
                layers=cfg["m3"]["llama_layers" if llama else "gpt2_layers"]
                layer_arg=layers if isinstance(layers,str) else ",".join(map(str,layers))
                for layout in ("default","balanced"):
                    key="m3_"+layout
                    if cs.get(key):continue
                    target=out/ident/key
                    worker(["--task","growth","--model",case["model"],"--hardware",str(inside(case["hardware"])),
                            "--source-run",cs["paise"],"--layout",layout,
                            "--contexts",",".join(map(str,contexts)),"--layers",layer_arg],target,ident+"-"+key)
                    cs[key]=str(target);save()
                if not cs.get("m3"):
                    target=out/ident/"m3-analysis"
                    python_job("analyze_m3.py",["--default",cs["m3_default"],"--balanced",cs["m3_balanced"],
                        "--threshold",str(cfg["m3"]["slowdown_threshold"]),
                        "--consecutive",str(cfg["m3"]["consecutive_checkpoints"]),
                        "--output-dir",str(target)],ident+"-m3")
                    cs["m3"]=str(target);save()
        state["status"]="stage_completed";state["last_completed_stage"]=a.stage;save()
        python_job("summarize_motivation.py",["--study-dir",str(out)],"summary-"+a.stage)
    except Exception as exc:
        state["status"]="stopped";state["failure"]=str(exc);save()
        print("MOTIVATION_STOPPED",exc,file=sys.stderr);return 1
    print("MOTIVATION_STUDY",out);return 0
if __name__=="__main__":raise SystemExit(main())
