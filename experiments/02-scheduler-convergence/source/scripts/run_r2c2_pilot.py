#!/usr/bin/env python3
"""Bounded R2C2 collection. Reuses the existing build and captured inputs."""
import argparse,datetime as dt,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def capture(argv):
    return subprocess.check_output(argv,cwd=ROOT,text=True).strip()
def memory(pid):
    rss=0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"): rss=int(line.split()[1])*1024
    except FileNotFoundError: pass
    available=0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):available=int(line.split()[1])*1024
    return rss,available

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",default="results/r2c2-pilot-20261024")
    p.add_argument("--samples",type=int,default=64);p.add_argument("--warmup",type=int,default=4)
    p.add_argument("--reference",type=int,default=8)
    p.add_argument("--timeout",type=int,default=240);p.add_argument("--budget",type=int,default=900)
    p.add_argument("--analyze-only",action="store_true")
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run in existing Ubuntu repository")
    out=(ROOT/a.output_dir).resolve()
    if not out.is_relative_to(ROOT/"results"):p.error("Keep new result directory inside results")
    if a.analyze_only:
        return subprocess.call([sys.executable,str(ROOT/"scripts/analyze_r2c2_pilot.py"),
                                "--study-dir",str(out)],cwd=ROOT)
    if a.samples<16 or a.reference<4 or a.timeout<=0 or a.budget<=0:p.error("Invalid sampling/budget")
    out.mkdir(parents=True,exist_ok=False)
    previous=json.loads((ROOT/"results/m3-layout-b2-20261023/study.json").read_text())
    sources={int(k):Path(v) for k,v in previous["sources"].items()}
    binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
    controls=dict(samples=a.samples,warmup=a.warmup,reference=a.reference,
                  hardware="configs/hardware/gpu_trace_512.json",
                  context_is_fixed=True,layer=0,layout="PAISE",kv_reservation=1024,
                  cases=[{"batch":b,"context":s} for b in (1,2) for s in (128,512)])
    core=[p for p in (ROOT/"src/paise").glob("*.py") if not p.name.startswith("r2c2_")]
    fingerprints={str(f.relative_to(ROOT)):sha(f) for f in core}
    plan={"started_at":dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
          "git_head":capture(["git","rev-parse","HEAD"]),
          "git_branch":capture(["git","branch","--show-current"]),
          "git_status":capture(["git","status","--porcelain=v1"]),
          "controls":controls,"timeout_seconds":a.timeout,"budget_seconds":a.budget,
          "source_runs":{str(k):str(v) for k,v in sources.items()},
          "existing_core_sha256":fingerprints,"binary_sha256":sha(binary),
          "new_source_sha256":{str(f.relative_to(ROOT)):sha(f) for f in
            [ROOT/"src/paise/r2c2_feedback.py",ROOT/"src/paise/r2c2_probe.py",
             ROOT/"configs/gem5/r2c2_pilot.py",Path(__file__),ROOT/"scripts/analyze_r2c2_pilot.py"]},
          "seed":"no new RNG; fixed nonzero captures originate from seed7 pretrained GPT2",
          "python":sys.version,"scope":"one-layer mechanism pilot; no complete LLM-PTP",
          "system_configuration_changed":False}
    dump(out/"plan.json",plan);state={"status":"running","cases":[]};dump(out/"study.json",state)
    start=time.monotonic()
    for condition in controls["cases"]:
        if time.monotonic()-start>=a.budget:
            state["status"]="budget_stopped";break
        b=condition["batch"];s=condition["context"];case=out/f"b{b}-s{s}";case.mkdir()
        limit=min(a.timeout,a.budget-(time.monotonic()-start))
        argv=[str(binary),"--outdir="+str(case/"m5out"),str(ROOT/"configs/gem5/r2c2_pilot.py"),
              "--root",str(ROOT),"--source",str(sources[b]),"--output",str(case),
              "--hardware",controls["hardware"],"--batch",str(b),"--context",str(s),
              "--samples",str(a.samples),"--reference",str(a.reference),"--warmup",str(a.warmup)]
        record={"batch":b,"context":s,"directory":str(case),"argv":argv,"status":"running"}
        state["cases"].append(record);dump(out/"study.json",state)
        print("CASE_START",b,s,"timeout",round(limit,1),flush=True)
        begin=time.monotonic();samples=[];peak=0;minimum=2**63;reason=None
        with (case/"stdout.log").open("wb") as log:
            proc=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                 start_new_session=True,env={**os.environ,"OPENBLAS_NUM_THREADS":"1",
                 "OMP_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
            while proc.poll() is None:
                rss,avail=memory(proc.pid);peak=max(peak,rss);minimum=min(minimum,avail)
                samples.append({"wall_seconds":time.monotonic()-begin,"rss_bytes":rss,"available_bytes":avail})
                if time.monotonic()-begin>limit:reason="timeout"
                elif rss>4.5*2**30 or avail<0.75*2**30:reason="memory_guard"
                if reason:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    break
                time.sleep(1)
            code=proc.wait()
        record.update(status="passed" if code==0 and (case/"result.json").is_file() else "failed",
                      exit_code=code,stop_reason=reason,wall_seconds=time.monotonic()-begin,
                      peak_child_rss_bytes=peak,min_system_available_bytes=minimum)
        dump(case/"execution.json",record);dump(case/"memory.json",samples);dump(out/"study.json",state)
        print("CASE_END",b,s,record["status"],code,"seconds",round(record["wall_seconds"],2),flush=True)
        if record["status"]!="passed":
            state["status"]="stopped_on_failure";break
    else:state["status"]="collection_completed"
    unchanged=all(sha(ROOT/name)==value for name,value in fingerprints.items())
    state.update(core_unchanged=unchanged,wall_seconds=time.monotonic()-start)
    if not unchanged:state["status"]="core_changed_during_collection"
    dump(out/"study.json",state)
    analysis=subprocess.call([sys.executable,str(ROOT/"scripts/analyze_r2c2_pilot.py"),
                              "--study-dir",str(out)],cwd=ROOT)
    return 0 if state["status"]=="collection_completed" and analysis==0 else 1

if __name__=="__main__":raise SystemExit(main())
