#!/usr/bin/env python3
"""Resume-safe bounded CPU functional/resource campaign; never labels C complete."""
import argparse,fcntl,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
PY="/home/lizr/software/venvs/research-base/bin/python"

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    temp=Path(str(path)+".new");temp.write_text(json.dumps(obj,indent=2)+"\n");temp.replace(path)
def available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):return int(line.split()[1])
    raise ValueError("MemAvailable missing")
def rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):return int(line.split()[1])
    except FileNotFoundError:pass
    return 0
def terminate(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()

def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);p.add_argument("--stage",choices=("prepare","run"),required=True)
    a=p.parse_args();study=Path(a.study).resolve()
    if not study.is_relative_to(ROOT/"results"):raise ValueError("stay inside project results")
    plan=json.loads((study/"plan.json").read_text())
    if any(arm["C"] for arm in plan["arms"]):raise ValueError("C permission not supplied")
    source_paths=["src/paise/ablation_pilot.py","scripts/ablation_pilot_worker.py",
        "scripts/run_ablation_pilot.py","src/paise/experiment.py","src/paise/layout.py",
        "src/paise/hardware.py","src/paise/dla_trace.py","src/paise/model.py",
        "src/paise/r2c2_feedback.py","tests/replay_pim_fp16.py"]
    runtime=dict(plan_sha256=sha(study/"plan.json"),
        source_sha256={name:sha(ROOT/name) for name in source_paths},
        hardware_sha256=sha(ROOT/plan["hardware"]),
        weights_sha256=sha(ROOT/plan["weights_dir"]/"model.safetensors"),
        python=sys.version,numpy=subprocess.check_output([PY,"-B","-c","import numpy;print(numpy.__version__)"],text=True).strip())
    if runtime["weights_sha256"]!=plan["weights_sha256"]:raise ValueError("pinned weights differ")
    runtime_path=study/"runtime.json"
    if runtime_path.exists():
        old=json.loads(runtime_path.read_text())
        if runtime!=old:raise ValueError("frozen source/config changed; preserve and create new study")
    else:dump(runtime_path,runtime)
    if a.stage=="prepare":
        print(json.dumps(dict(status="prepared",study=str(study),runtime=runtime),indent=2));return
    lock=(study/"controller.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    state_path=study/"study.json"
    state=json.loads(state_path.read_text()) if state_path.exists() else dict(status="prepared",cases={},ledger=[])
    progress_path=ROOT/"reports/ablation-progress-20261104.json"
    def save():
        state["controller_pid"]=os.getpid();state["updated_utc"]=datetime.now(timezone.utc).isoformat()
        state["consumed_wall_seconds"]=sum(row.get("wall_seconds",0) for row in state["ledger"])
        dump(state_path,state)
        progress=json.loads(progress_path.read_text())
        progress.update(status=state["status"],study=str(study),state=str(state_path),
            controller_pid=os.getpid(),active_case=state.get("active_case"),
            complete_cases=len(state["cases"]),expected_cases=len(plan["arms"])*len(plan["batches"]),
            formal_four_arm_completed=False,scope=plan["scope"])
        dump(progress_path,progress)
    state["status"]="running";save()
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    for batch in plan["batches"]:
        for arm in plan["arms"]:
            key=f"b{batch}-{arm['id']}"
            if key in state["cases"]:
                record=state["cases"][key];path=Path(record["out"])
                if sha(path/"result.json")!=record["result_sha256"]:raise ValueError("saved case drift")
                continue
            if available()<plan["limits"]["min_mem_available_mib"]*1024:
                state["status"]="resource_guard_before_launch";save();return 1
            if state["consumed_wall_seconds"]>=plan["limits"]["total_seconds"]:
                state["status"]="budget_stop";save();return 1
            out=study/"cases"/key
            if out.exists():raise ValueError("incomplete attempt retained; inspect before explicit recovery: "+str(out))
            out.parent.mkdir(parents=True,exist_ok=True)
            command=[PY,"-B",str(ROOT/"scripts/ablation_pilot_worker.py"),"--study",str(study),
                "--arm",arm["id"],"--batch",str(batch),"--output",str(out)]
            logpath=study/(key+".log")
            with logpath.open("x") as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row=dict(case=key,command=command,pid=proc.pid,started_utc=datetime.now(timezone.utc).isoformat(),out=str(out))
                state["active_case"]=key;state["ledger"].append(row);save()
                start=time.monotonic();peak=0;minimum=available();low=0;reason=None
                while proc.poll() is None:
                    free=available();minimum=min(minimum,free);peak=max(peak,rss(proc.pid))
                    low=low+1 if free<plan["limits"]["min_mem_available_mib"]*1024 else 0
                    if low>=2:reason="memory_guard"
                    if time.monotonic()-start>plan["limits"]["per_run_seconds"]:reason="timeout"
                    if reason:terminate(proc);break
                    time.sleep(3)
                row.update(exit_code=proc.returncode,wall_seconds=time.monotonic()-start,
                    peak_rss_kib=peak,min_mem_available_kib=minimum,termination_reason=reason,
                    ended_utc=datetime.now(timezone.utc).isoformat(),log=str(logpath))
            receipt=study/(key+"-execution.json");dump(receipt,row)
            if proc.returncode or reason or not (out/"result.json").exists():
                state["status"]="failed";save();return 1
            result=json.loads((out/"result.json").read_text())
            if result["status"]!="completed_resource_model_pilot":raise ValueError("case not complete")
            state["cases"][key]=dict(out=str(out),result_sha256=sha(out/"result.json"),
                numerical_sha256=sha(out/"numerical.npz"),execution=str(receipt))
            state["active_case"]=None;save()
    state["status"]="AB_pilot_completed_C_pending";save()
    print(json.dumps(dict(status=state["status"],cases=len(state["cases"]),study=str(study))))
    return 0
if __name__=="__main__":raise SystemExit(main())

