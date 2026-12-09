#!/usr/bin/env python3
"""Locked, resumable one-child research queue with real exit/hash evidence."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p=Path(p);tmp=Path(str(p)+".new");tmp.write_text(json.dumps(v,indent=2)+"\n");tmp.replace(p)
def available():
    return next(int(x.split()[1]) for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
def rss(pid):
    try:return next(int(x.split()[1]) for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS:"))
    except (FileNotFoundError,StopIteration):return 0
def end(proc):
    if proc.poll() is not None:return
    os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
def main():
    p=argparse.ArgumentParser();p.add_argument("--queue",required=True);a=p.parse_args()
    queue=Path(a.queue).resolve();study=queue.parent
    if not study.is_relative_to(ROOT/"results"):raise ValueError("queue outside research results")
    plan=json.loads(queue.read_text())
    for n,h in plan["source_sha256"].items():
        if sha(ROOT/n)!=h:raise ValueError("frozen source drift: "+n)
    lock=(study/(plan["id"]+".lock")).open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    statepath=study/(plan["id"]+"-controller.json")
    state=json.loads(statepath.read_text()) if statepath.exists() else dict(queue=str(queue),queue_sha256=sha(queue),jobs=[])
    if state["queue_sha256"]!=sha(queue):raise ValueError("frozen queue changed")
    progress=ROOT/"reports/ablation-research-20261105.json"
    def update(status,active=None):
        state.update(status=status,controller_pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat())
        save(statepath,state)
        v=json.loads(progress.read_text());v.update(status=status,active_jobs=[] if active is None else [active],
            controller_receipt=str(statepath),updated_utc=state["updated_utc"]);save(progress,v)
    for job in plan["jobs"]:
        existing=next((x for x in state["jobs"] if x["label"]==job["label"]),None)
        if existing:
            if existing.get("exit_code")!=0:raise ValueError("preserved failed/incomplete attempt; use a new queue after diagnosis")
            if any(sha(p)!=h for p,h in existing["artifact_sha256"].items()):raise ValueError("result drift")
            continue
        if available()<plan["limits"]["min_available_mib"]*1024:raise RuntimeError("memory guard before launch")
        logpath=study/(job["label"]+".log")
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
        with logpath.open("x") as log:
            proc=subprocess.Popen(job["command"],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            row=dict(label=job["label"],command=job["command"],pid=proc.pid,
                started_utc=datetime.now(timezone.utc).isoformat(),log=str(logpath))
            state["jobs"].append(row);update("running_"+plan["id"],row)
            start=time.monotonic();peak=0;minimum=available();low=0;reason=None
            while proc.poll() is None:
                free=available();minimum=min(minimum,free);peak=max(peak,rss(proc.pid))
                low=low+1 if free<plan["limits"]["min_available_mib"]*1024 else 0
                if low>=2:reason="memory_guard"
                if time.monotonic()-start>plan["limits"]["per_job_seconds"]:reason="timeout"
                if reason:end(proc);break
                time.sleep(2)
            row.update(exit_code=proc.returncode,ended_utc=datetime.now(timezone.utc).isoformat(),
                wall_seconds=time.monotonic()-start,peak_rss_kib=peak,min_available_kib=minimum,termination_reason=reason)
        row["artifact_sha256"]={p:sha(p) for p in job["artifacts"] if Path(p).is_file()}
        save(study/(job["label"]+"-execution.json"),row)
        if row["exit_code"] or reason or len(row["artifact_sha256"])!=len(job["artifacts"]):
            update("failed_"+plan["id"]);return 1
        update("completed_job_"+plan["id"])
    update("completed_"+plan["id"])
    print(json.dumps({"status":state["status"],"jobs":len(state["jobs"])}),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
