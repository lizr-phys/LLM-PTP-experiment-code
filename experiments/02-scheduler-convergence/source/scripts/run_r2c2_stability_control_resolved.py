#!/usr/bin/env python3
"""Extra fixed-PIM controls;21 online estimator states share each new PIM stream."""
import argparse,ast,concurrent.futures as cf,csv,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import run_r2c2_closedloop as base
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--resume",action="store_true");p.add_argument("--primary",default="results/r2c2-closedloop-v3-20261029")
    a=p.parse_args();out=Path(a.output).resolve()
    if not out.is_relative_to(ROOT/"results"):raise ValueError("Project results only")
    out.mkdir(parents=True,exist_ok=True)
    primary=(ROOT/a.primary).resolve();inputs=ROOT/"results/r2c2-closedloop-20261029/inputs"
    if not primary.is_relative_to(ROOT/"results"):raise ValueError("Primary must be in project results")
    while not (primary/"plan.json").exists():time.sleep(10)
    cache=ROOT/"results/r2c2-closedloop-cache-validation-20261029/profiles"
    os.environ["PAISE_DLA_PROFILE_CACHE"]=str(cache)
    cases=[dict(name=f"b{b}-c{c}",batch=b,context=c,capacity=1024,seed=7,
               mode="fixed",samples=80,bias=-.99,lambda_value=.8,growth=False)
           for b in (4,8,16,32) for c in (128,512,1024)]
    guard=base.guards()
    for n in ("configs/gem5/r2c2_stability_control.py","scripts/dla_profile_cache.py",
              "scripts/run_r2c2_stability_control_resolved.py"):
        guard[n]=base.sha(ROOT/n)
    plan=dict(registered_at=base.stamp(),cases=cases,primary=str(primary),window=8,hold=8,
        epsilon=.01,lambdas=[i/100 for i in range(70,91)],bias=-.99,
        physical_processes=12,paired_parameter_conditions=252,operator_endpoints=504,
        samples_per_process=80,maximum_workers=2,timeout_seconds=7200,
        worker_rule="Use2 only if2*(largest qualified primary fixed-process RSS+512MiB)+1GiB fits current available memory, otherwise1",
        scope="Estimator control at fixed PIM placement, distinct from actual closed-loop placement",
        shared_actual_stream=True,online_shadow_updates=True,independent_hardware_replicates=False,
        primary_must_pass_before_sampling=True)
    if (out/"plan.json").exists():
        if not a.resume:raise ValueError("Use --resume; never overwrite a registered control")
        if json.loads((out/"provenance-before.json").read_text())["guard"]!=guard:raise ValueError("Runtime changed")
    else:
        base.dump(out/"plan.json",plan);base.dump(out/"provenance-before.json",dict(
            at=base.stamp(),guard=guard,inputs=json.loads((inputs/"inputs.json").read_text()),
            primary_plan_sha256=base.sha(primary/"plan.json"),host_time_is_not_simulated_time=True))
        rows=[]
        for c in cases:
            for l in plan["lambdas"]:
                n=max(1,math.ceil(math.log(.01/.99)/math.log(l)-1e-12));k=n+7
                for op in ("AS","AV"):rows.append(dict(batch=c["batch"],context=c["context"],
                    capacity=1024,operator=op,lambda_value=l,ideal_confirmed_update=k,
                    ideal_confirmed_observation=k+7,epsilon=.01,hold=8,window=8,bias=-.99))
        with (out/"theory-preregistered.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    base.dump(out/"study.json",dict(status="waiting_for_primary",planned=12,completed=0))
    while True:
        file=primary/"study.json"
        status=json.loads(file.read_text())["status"] if file.exists() else "running"
        if status=="passed":break
        if status=="incomplete":raise RuntimeError("Primary collection incomplete; do not fabricate scale controls")
        time.sleep(10)
    refs=json.loads((primary/"references.json").read_text())
    for c in cases:
        source=primary/"cases"/f"scale-b{c['batch']}-c{c['context']}-s7-l80-e-99-fixed"
        result=json.loads((source/"result.json").read_text());receipt=json.loads((source/"execution.json").read_text())
        if result["status"]!="passed" or receipt["exit_code"]!=0:raise ValueError("Unqualified fixed-PIM prefix")
        if any(result["resources"][op].get("pim")!=32 for op in ("AS","AV")):raise ValueError("Cannot force this control with frozen bias")
    namespace=dict(vars(base),out=out,inputs=inputs)
    node=next(n for n in ast.walk(ast.parse((ROOT/"scripts/run_r2c2_closedloop.py").read_text()))
              if isinstance(n,ast.FunctionDef) and n.name=="execute")
    source=ast.unparse(node).replace("configs/gem5/r2c2_closedloop.py","configs/gem5/r2c2_stability_control.py").replace("2400","7200")
    exec(compile(source,"<frozen-control-execute>","exec"),namespace)
    finished=[];failed=[]
    def execute(c):
        key=f"b{c['batch']}-c{c['context']}-p1024";reference=Path(refs[key])
        r=namespace["execute"]("cases/"+c["name"],c,reference)
        cell=out/"cases"/c["name"]
        if r["status"]!="passed":raise ValueError(r["status"])
        summary=json.loads((cell/"shadow-summary.json").read_text())
        if summary["completed_observations"]!=80 or summary["online_states"]!=42:raise ValueError("Incomplete shadow states")
        record=json.loads((cell/"execution.json").read_text())
        for f in ("shadow-feedback.csv","shadow-summary.json","shadow-theory-before-sampling.json"):
            record[f.replace(".","_")+"_sha256"]=base.sha(cell/f)
        record["dla_cache_audit_sha256"]=base.sha(cell/"m5out/dla-cache-audit.json")
        record["environment"]=dict(PAISE_DLA_PROFILE_CACHE=str(cache))
        base.dump(cell/"execution.json",record)
        # The instrumentation must preserve the already qualified physical prefix.
        prior=primary/"cases"/f"scale-b{c['batch']}-c{c['context']}-s7-l80-e-99-fixed"
        checks={}
        for name in ("observations.csv","steps.csv","events.jsonl"):
            target=(prior/name).read_text().splitlines();actual=(cell/name).read_text().splitlines()
            checks[name]=target==actual[:len(target)]
            if not checks[name]:raise ValueError("Shadow instrumentation changed actual prefix: "+name)
        base.dump(cell/"prefix-equivalence.json",dict(status="passed",source=str(prior),checks=checks))
        return c["name"]
    peaks=[json.loads((primary/"cases"/f"scale-b{c['batch']}-c{c['context']}-s7-l80-e-99-fixed"/"execution.json").read_text())["peak_rss_bytes"] for c in cases]
    available=base.avail();workers=2 if 2*(max(peaks)+512*1024**2)+1024**3<available else 1
    base.dump(out/"resource-selection.json",dict(at=base.stamp(),workers=workers,primary_max_peak_rss_bytes=max(peaks),available_bytes=available,rule=plan["worker_rule"]))
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(execute,c):c for c in cases}
        for future in cf.as_completed(pending):
            c=pending[future]
            try:finished.append(future.result())
            except Exception as error:failed.append(dict(case=c["name"],error=str(error)))
            base.dump(out/"study.json",dict(status="running",planned=12,completed=len(finished),
                finished=sorted(finished),failures=failed,at=base.stamp()))
    after=base.guards()
    for n in ("configs/gem5/r2c2_stability_control.py","scripts/dla_profile_cache.py","scripts/run_r2c2_stability_control_resolved.py"):
        after[n]=base.sha(ROOT/n)
    changed={k:dict(before=v,after=after.get(k)) for k,v in guard.items() if after.get(k)!=v}
    status="passed" if len(finished)==12 and not failed and not changed else "incomplete"
    base.dump(out/"study.json",dict(status=status,planned=12,completed=len(finished),finished=sorted(finished),
        failures=failed,changed_runtime_files=changed,ended_at=base.stamp()))
    if status!="passed":raise RuntimeError("Fixed-placement controls incomplete")
if __name__=="__main__":main()
