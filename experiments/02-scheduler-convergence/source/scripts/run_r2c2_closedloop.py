#!/usr/bin/env python3
"""Frozen-plan collector for actual selected-device experiments on Ubuntu."""
import argparse,concurrent.futures as cf,csv,datetime as dt,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests")]
from paise.r2c2_grid import sha,dump
from paise.r2c2_closedloop import prepare
PYTHON="/home/lizr/software/venvs/research-base/bin/python"
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()
def avail():
    return int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines()
                    if x.startswith("MemAvailable:")))*1024
def resident(pid):
    try:return int(next(x.split()[1] for x in Path(f"/proc/{pid}/status").read_text().splitlines()
                        if x.startswith("VmRSS:")))*1024
    except (FileNotFoundError,StopIteration):return 0
def guards():
    files=[p for n in ("src/paise","configs/hardware") for p in (ROOT/n).rglob("*")
           if p.is_file() and p.suffix in (".py",".json",".ini")]
    files += [ROOT/"configs/gem5/r2c2_closedloop.py",ROOT/"scripts/run_r2c2_closedloop.py",
              ROOT/"vendor/gem5-pim/build/X86/gem5.opt"]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
def make_cases(pilot=False):
    cases=[]
    def add(tag,b,c,cap,seed,lam,bias,n,growth=False):
        for mode in ("fixed","online","calibrated"):
            name=f"{tag}-b{b}-c{c}-s{seed}-l{round(lam*100)}-e{round(bias*100)}-{mode}"
            cases.append(dict(name=name,tag=tag,batch=b,context=c,capacity=cap,seed=seed,
                lambda_value=lam,bias=bias,samples=n,growth=growth,mode=mode))
    if pilot:
        for bias in (-.99,):add("pilot",1,128,128,7,.8,bias,32)
        return cases
    for b in (1,2):
        for seed in (7,11,23):
            for lam in (.7,.8,.9):add("core",b,128,128,seed,lam,-.99,64)
        for bias in (-.8,0,.8):add("bias",b,128,128,7,.8,bias,64)
        for seed in (7,11,23):add("growth",b,128,256,seed,.8,-.99,64,True)
    for b in (4,8,16,32):
        for c in (128,512,1024):add("scale",b,c,1024,7,.8,-.99,32)
    return cases
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--pilot",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--prepare-only",action="store_true");p.add_argument("--inputs")
    a=p.parse_args();out=Path(a.output).resolve()
    if sys.platform!="linux" or not out.is_relative_to(ROOT/"results") or a.workers not in (1,2):
        p.error("Ubuntu / project results / max2 workers required")
    out.mkdir(parents=True,exist_ok=True);inputs=Path(a.inputs).resolve() if a.inputs else out/"inputs"
    inputs.mkdir(parents=True,exist_ok=True)
    if not (inputs/"inputs.json").exists():prepare(ROOT,inputs,[7] if a.pilot else [7,11,23],1 if a.pilot else 32)
    meta=json.loads((inputs/"inputs.json").read_text())
    for row in meta:
        if sha(row["path"])!=row["sha256"]:raise ValueError("Changed fixture")
    if a.prepare_only:return
    cases=make_cases(a.pilot)
    refs=sorted({(x["batch"],x["context"],x["capacity"]) for x in cases})
    plan=dict(registered_at=stamp(),cases=cases,reference_geometry=refs,reference_seed=7,
        reference_samples=40,reference_warmup=8,precision_gate=.002,
        precision_recovery="independent fresh calibration with160 observations; original failure retained",
        window=8,epsilon_relative_prediction=.01,hold=8,
        source_scope="pretrained layer0 fragment, seeded random token contexts; not autoregressive generation",
        modes=["fixed eta1","online eta1","online independent-reference eta"],
        bias_scope="controlled PIM prediction error, including -99% stress; not natural PAISE error",
        gpu_timing="existing architectural model; device calibration absent",
        scheduler_overhead="host runtime excluded; report break-even time only",
        mirrored_KV="canonical GPU and resident PIM mirror maintained for all choices; charged every step",
        scale_scope="single independent input state per geometry,32 steps; fixed physical KV1024 within batch",
        repeat_scope="core/growth have3 independent input states, not stochastic timing replicas",
        paper_alignment="Algorithm1 dimensioned per-call specialization; Fig7 original full configuration unavailable")
    guard=guards()
    if (out/"plan.json").exists():
        if not a.resume:raise ValueError("Use --resume; preserve existing experiment")
        previous=json.loads((out/"plan.json").read_text())
        if previous["cases"]!=cases:raise ValueError("Plan changed")
        if json.loads((out/"provenance-before.json").read_text())["guard"]!=guard:raise ValueError("Runtime changed")
    else:
        dump(out/"plan.json",plan)
        dump(out/"provenance-before.json",dict(at=stamp(),guard=guard,python=sys.version,
             git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
             libraries={n:__import__(n).__version__ for n in ("numpy","scipy","matplotlib")},inputs=meta))
    def execute(name,cfg,reference=None,n_override=None):
        cell=out/name;cell.mkdir(parents=True,exist_ok=True)
        recpath=cell/"execution.json"
        if recpath.exists():
            rec=json.loads(recpath.read_text())
            if rec.get("exit_code") not in (0,1):raise ValueError("Preserve unfinished run: "+name)
            if (cell/"result.json").exists() and sha(cell/"result.json")==rec.get("result_sha256"):
                return json.loads((cell/"result.json").read_text())
            raise ValueError("Cannot resume incomplete evidence: "+name)
        fixture=inputs/f"seed{cfg['seed']}.npz"
        argv=[str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(cell/"m5out"),
              str(ROOT/"configs/gem5/r2c2_closedloop.py"),"--root",str(ROOT),
              "--input",str(fixture),"--output",str(cell)]
        for k in ("mode","batch","context","capacity","seed","samples","bias"):
            argv+=["--"+k,str(n_override if k=="samples" and n_override else cfg[k])]
        argv+=["--lambda-value",str(cfg["lambda_value"])]
        if cfg.get("growth"):argv+=["--growth"]
        if reference:argv+=["--reference",str(reference)]
        rec=dict(started_at=stamp(),argv=argv,cwd=str(ROOT),input_sha256=sha(fixture),config=cfg)
        if avail()<int(1.3*1024**3):raise RuntimeError("Insufficient memory before run")
        start=time.monotonic();peak=0;reason="completed"
        with (cell/"stdout.log").open("wb") as log,(cell/"memory.csv").open("w",newline="") as mf:
            mw=csv.writer(mf);mw.writerow(["wall_seconds","rss_bytes","available_bytes"])
            proc=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
            rec["pid"]=proc.pid;dump(recpath,rec)
            while proc.poll() is None:
                elapsed=time.monotonic()-start;r=resident(proc.pid);v=avail();peak=max(peak,r)
                mw.writerow([round(elapsed,2),r,v]);mf.flush()
                if elapsed>2400 or r>int(3.8*1024**3) or v<512*1024**2:
                    reason="timeout" if elapsed>2400 else "memory_guard"
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    break
                time.sleep(1)
            rc=proc.wait()
        rec.update(exit_code=rc,ended_at=stamp(),wall_seconds=time.monotonic()-start,
                   peak_rss_bytes=peak,outcome=reason)
        for f in ("result.json","observations.csv","steps.csv","theory-before-sampling.json","events.jsonl"):
            if (cell/f).exists():rec[f.replace(".","_")+"_sha256"]=sha(cell/f)
        rec["result_sha256"]=sha(cell/"result.json") if (cell/"result.json").exists() else None
        dump(recpath,rec)
        if rc and not (cell/"result.json").exists():raise RuntimeError(name+": process failed rc="+str(rc))
        result=json.loads((cell/"result.json").read_text())
        if rc and result["status"]!="calibration_precision_gate_failed":raise RuntimeError(name+": "+result["status"])
        print("CL_DONE",name,result["status"],round(rec["wall_seconds"],1),flush=True)
        return result
    resolved={}
    for b,c,cap in refs:
        key=f"b{b}-c{c}-p{cap}"
        cfg=dict(batch=b,context=c,capacity=cap,seed=7,mode="calibration",samples=40,
                 bias=-.99,lambda_value=.8,growth=False)
        result=execute("reference/"+key,cfg)
        path=out/"reference"/key/"result.json"
        if result["status"]!="passed":
            result=execute("reference-recovery/"+key,cfg,n_override=160)
            path=out/"reference-recovery"/key/"result.json"
        if result["status"]!="passed":raise RuntimeError("Reference precision unresolved: "+key)
        resolved[key]=str(path)
    dump(out/"references.json",resolved)
    finished=[];failed=[]
    def one(cfg):
        key=f"b{cfg['batch']}-c{cfg['context']}-p{cfg['capacity']}"
        return execute("cases/"+cfg["name"],cfg,resolved[key])
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(one,c):c for c in cases}
        for future in cf.as_completed(jobs):
            cfg=jobs[future]
            try:
                result=future.result()
                if result["status"]!="passed":raise RuntimeError(result["status"])
                finished.append(cfg["name"])
            except Exception as error:failed.append(dict(name=cfg["name"],error=str(error)))
            dump(out/"study.json",dict(status="running",planned=len(cases),completed=len(finished),
                 finished=sorted(finished),failures=failed,at=stamp()))
    after=guards()
    changed={k:{"before":v,"after":after.get(k)} for k,v in guard.items() if after.get(k)!=v}
    state=dict(status="passed" if not failed and not changed and len(finished)==len(cases) else "incomplete",
        planned=len(cases),completed=len(finished),finished=sorted(finished),failures=failed,
        changed_runtime_files=changed,ended_at=stamp())
    dump(out/"study.json",state)
    if state["status"]!="passed":raise RuntimeError("Study incomplete")
if __name__=="__main__":main()
