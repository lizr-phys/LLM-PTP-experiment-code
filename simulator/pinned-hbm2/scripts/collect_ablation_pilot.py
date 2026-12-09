#!/usr/bin/env python3
"""Two A-activation diagnostics followed by independent numerical verification."""
import json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_ablation_pilot import available,rss,terminate,dump,sha,PY

def main():
    study=ROOT/"results/ablation-pilot-20261104"
    state=json.loads((study/"study.json").read_text())
    if state["status"]!="AB_pilot_completed_C_pending" or len(state["cases"])!=8:
        raise ValueError("complete the frozen primary pilot first")
    # No source used by the completed primary cases may be changed.
    runtime=json.loads((study/"runtime.json").read_text())
    for name,h in runtime["source_sha256"].items():
        if sha(ROOT/name)!=h:raise ValueError("primary source changed: "+name)
    diag=study/"fixed-pim-diagnostic";diag.mkdir(exist_ok=False)
    plan=json.loads((study/"plan.json").read_text())
    plan.update(scope="A activation diagnostic: fixed AS+AV, C=0, no B efficacy claim",
        batches=[1],arms=[dict(id="fixed_A",A=True,B=False,C=False,label="fixed AS+AV, ATU ingress"),
                         dict(id="fixed_software",A=False,B=False,C=False,label="fixed AS+AV, software ingress")],
        diagnostic_reason="Natural unbiased primary pilot chose GPU exclusively; use a paired fixed PIM path to activate A without changing hardware or delays.")
    dump(diag/"plan.json",plan)
    report=dict(status="running",jobs=[],cases={},primary_plan_sha256=runtime["plan_sha256"],
        source_sha256={name:sha(ROOT/name) for name in
            ("src/paise/ablation_fixed.py","scripts/ablation_fixed_worker.py","scripts/collect_ablation_pilot.py","scripts/check_ablation_pilot.py")})
    path=study/"supplementary-collector.json"
    progress_path=ROOT/"reports/ablation-progress-20261104.json"
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    jobs=[]
    for arm in plan["arms"]:
        out=diag/"cases"/arm["id"]
        jobs.append((arm["id"],[PY,"-B",str(ROOT/"scripts/ablation_fixed_worker.py"),"--study",str(diag),
            "--arm",arm["id"],"--batch","1","--output",str(out)],out))
    jobs.append(("independent-reference",[PY,"-B",str(ROOT/"scripts/check_ablation_pilot.py"),
        "--study",str(study)],None))
    for label,command,out in jobs:
        if available()<768*1024:raise ValueError("insufficient available memory before launch")
        started=time.monotonic();reason=None;low=0;peak=0;minimum=available()
        logpath=study/(label+".log")
        with logpath.open("x") as log:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record=dict(label=label,command=command,pid=proc.pid,started_utc=datetime.now(timezone.utc).isoformat())
            report["jobs"].append(record);dump(path,report)
            progress=json.loads(progress_path.read_text());progress.update(
                status="running_activation_diagnostic_and_independent_check",
                supplementary=str(path),active_case=label,supplementary_pid=os.getpid())
            dump(progress_path,progress)
            while proc.poll() is None:
                free=available();minimum=min(minimum,free);peak=max(peak,rss(proc.pid))
                low=low+1 if free<768*1024 else 0
                if low>=2:reason="memory_guard"
                if time.monotonic()-started>1800:reason="timeout"
                if reason:terminate(proc);break
                time.sleep(3)
            record.update(exit_code=proc.returncode,wall_seconds=time.monotonic()-started,
                termination_reason=reason,peak_rss_kib=peak,min_available_kib=minimum,log=str(logpath))
        dump(path,report)
        if proc.returncode or reason:
            report["status"]="failed";dump(path,report);return 1
        if out:
            result=json.loads((out/"result.json").read_text())
            if result["decisions"].get("pim")!=384 or result["decisions"].get("gpu",0):
                raise ValueError("fixed diagnostic did not activate every AS/AV call")
            report["cases"][label]=dict(out=str(out),result_sha256=sha(out/"result.json"),
                numerical_sha256=sha(out/"numerical.npz"))
            dump(path,report)
    report["status"]="completed";dump(path,report)
    progress=json.loads(progress_path.read_text());progress.update(
        status="AB_pilot_and_activation_diagnostic_completed_C_pending",
        active_case=None,supplementary=str(path),formal_four_arm_completed=False)
    dump(progress_path,progress)
    print(json.dumps(dict(status=report["status"],jobs=len(report["jobs"]))))
    return 0
if __name__=="__main__":raise SystemExit(main())

