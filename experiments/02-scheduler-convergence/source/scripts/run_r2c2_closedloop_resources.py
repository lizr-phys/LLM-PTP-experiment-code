#!/usr/bin/env python3
"""Frozen replacement collection with qualified deterministic DLA cost caching."""
import argparse,ast,concurrent.futures as cf,heapq,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import run_r2c2_closedloop as base
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--resume",action="store_true");p.add_argument("--wait-for-pid",type=int)
    a=p.parse_args();out=Path(a.output).resolve();old=ROOT/"results/r2c2-closedloop-20261029";prior=ROOT/"results/r2c2-closedloop-v2-20261029"
    if not out.is_relative_to(ROOT/"results") or out in (old,prior):raise ValueError("New project results directory required")
    out.mkdir(parents=True,exist_ok=True)
    qualification=ROOT/"results/r2c2-closedloop-cache-validation-20261029/qualification.json"
    q=json.loads(qualification.read_text())
    if q["status"]!="passed":raise ValueError("Cache is not qualified")
    for n,h in q["source_sha256"].items():
        if base.sha(ROOT/n)!=h:raise ValueError("Cache validation source changed")
    inputs=old/"inputs";meta=json.loads((inputs/"inputs.json").read_text())
    for r in meta:
        if base.sha(r["path"])!=r["sha256"]:raise ValueError("Input changed")
    oldguard=json.loads((old/"provenance-before.json").read_text())["guard"]
    for n,h in oldguard.items():
        if base.sha(ROOT/n)!=h:raise ValueError("Original runtime changed")
    def guard():
        g=base.guards()
        for n in ("scripts/dla_profile_cache.py","configs/gem5/r2c2_closedloop_cached.py",
                  "scripts/run_r2c2_closedloop_resources.py"):
            g[n]=base.sha(ROOT/n)
        g[str(qualification.relative_to(ROOT))]=base.sha(qualification)
        return g
    frozen=guard();cases=base.make_cases(False)
    cache=qualification.parent/"profiles"
    os.environ["PAISE_DLA_PROFILE_CACHE"]=str(cache)
    def evidence(cell,status="passed"):
        try:
            rec=json.loads((cell/"execution.json").read_text());r=json.loads((cell/"result.json").read_text())
            if rec.get("exit_code")!=(0 if status=="passed" else 1) or r.get("status")!=status:return None
            if base.sha(cell/"result.json")!=rec.get("result_sha256"):return None
            for n in ("observations.csv","steps.csv","events.jsonl"):
                if base.sha(cell/n)!=rec.get(n.replace(".","_")+"_sha256"):return None
            if r["hardware_sha256"]!=base.sha(ROOT/"configs/hardware/gpu_trace_512.json"):return None
            if r["input_sha256"]!=base.sha(inputs/f"seed{r['seed']}.npz"):return None
            return r
        except (OSError,KeyError,ValueError):return None
    reuse={}
    for c in cases:
        cell=prior/"cases"/c["name"];r=evidence(cell)
        if r is None:cell=old/"cases"/c["name"];r=evidence(cell)
        if r is None:continue
        for k in ("batch","context","capacity","seed","mode","samples","growth","bias","lambda_value"):
            if r[k]!=c[k]:raise ValueError("Reuse parameter mismatch")
        reuse[c["name"]]=dict(path=str(cell),execution_sha256=base.sha(cell/"execution.json"),
                            result_sha256=base.sha(cell/"result.json"))
    plan=dict(registered_at=base.stamp(),cases=cases,
        reference_geometry=sorted({(c["batch"],c["context"],c["capacity"]) for c in cases}),
        reference_seed=7,reference_sample_levels=[40,160,1280],precision_gate=.002,window=8,hold=8,
        epsilon_relative_prediction=.01,old_plan_sha256=base.sha(old/"plan.json"),
        cache_qualification_sha256=base.sha(qualification),reused_qualified_cases=reuse,
        interruption_evidence=str(prior/"host-watchdog-checkpoint.json"),changed_placement_or_stability_parameters=False,
        host_timeout_seconds=14400,changed_calibration_sampling_policy=True,
        calibration_policy="40 then fresh full-period-balanced sampling from exact earlier calibration periods, followed by160/1280 fallbacks; precision gate remains0.002",
        prior_plan_sha256=base.sha(prior/"plan.json"),
        change="Extend host watchdog; add period-balanced independent calibration; retain every actual PIM operation and simulated cost",
        prior_failed_reference_attempts_preserved=True,workers=2,
        gpu_timing="architectural model, not measured GPU",scope="pretrained GPT2 layer0 attention fragment")
    if (out/"plan.json").exists():
        if not a.resume:raise ValueError("Use --resume for this recorded replacement plan")
        previous=json.loads((out/"plan.json").read_text())
        if previous["cases"]!=cases or json.loads((out/"provenance-before.json").read_text())["guard"]!=frozen:
            raise ValueError("Cannot resume changed runtime")
    else:
        base.dump(out/"plan.json",plan);base.dump(out/"provenance-before.json",dict(
            at=base.stamp(),guard=frozen,inputs=meta,base_runtime_guard=oldguard,
            cache_qualification=str(qualification),environment=dict(PAISE_DLA_PROFILE_CACHE=str(cache)),
            git_head=base.subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            git_status=base.subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
            python=sys.version,libraries={n:__import__(n).__version__ for n in ("numpy","scipy","matplotlib")}))
    exploratory=prior/"reference-period-theory-before-finish.json"
    if exploratory.exists() and not (out/exploratory.name).exists():(out/exploratory.name).write_bytes(exploratory.read_bytes())
    while a.wait_for_pid and Path(f"/proc/{a.wait_for_pid}/cmdline").exists():
        command=Path(f"/proc/{a.wait_for_pid}/cmdline").read_bytes().replace(b"\0",b" ").decode()
        if "scripts/run_r2c2_closedloop_cached.py" not in command:break
        base.dump(out/"waiting.json",dict(status="waiting_for_checkpoint",pid=a.wait_for_pid,at=base.stamp()))
        time.sleep(10)
    (out/"cases").mkdir(exist_ok=True)
    for name,rec in reuse.items():
        target=out/"cases"/name
        if not target.exists():target.symlink_to(rec["path"],target_is_directory=True)
        elif target.resolve()!=Path(rec["path"]).resolve():raise ValueError("Reuse link differs")
    node=next(n for n in ast.walk(ast.parse((ROOT/"scripts/run_r2c2_closedloop.py").read_text()))
              if isinstance(n,ast.FunctionDef) and n.name=="execute")
    source=ast.unparse(node).replace("configs/gem5/r2c2_closedloop.py","configs/gem5/r2c2_closedloop_cached.py").replace("2400","14400")
    namespace=dict(vars(base),out=out,inputs=inputs);exec(compile(source,"<qualified-cached-execute>","exec"),namespace)
    def execute(name,cfg,reference=None):
        r=namespace["execute"](name,cfg,reference)
        cell=out/name;recpath=cell/"execution.json"
        rec=json.loads(recpath.read_text())
        audit=cell/"m5out/dla-cache-audit.json"
        if rec.get("exit_code")==0:
            if not audit.exists():raise ValueError("Missing deterministic cache audit")
            rec["dla_cache_audit_sha256"]=base.sha(audit)
            rec["environment"]=dict(PAISE_DLA_PROFILE_CACHE=str(cache))
            rec["host_timeout_seconds"]=14400
            base.dump(recpath,rec)
        return r
    refs={};failures=[];finished=[];reference_attempts=[];new_cases=[]
    def reference_job(geometry):
        b,c,cap=geometry;key=f"b{b}-c{c}-p{cap}"
        candidates=[]
        for root in (out,prior):
            f=root/"references.json"
            if f.exists():
                mapping=json.loads(f.read_text())
                if key in mapping:candidates.append(Path(mapping[key]).parent)
            if (root/"reference-attempts").exists():
                candidates.extend(sorted((root/"reference-attempts").glob(key+"-n*")))
        candidates.extend(old/prefix/key for prefix in ("reference-recovery","reference"))
        required=set()
        for cfg in cases:
            if (cfg["batch"],cfg["context"],cfg["capacity"])!=geometry:continue
            if cfg["name"] in reuse:
                required.add(json.loads((Path(reuse[cfg["name"]]["path"])/"result.json").read_text())["reference_sha256"])
        if len(required)>1:raise ValueError("Mixed prior reference means")
        for cell in candidates:
            r=evidence(cell)
            if r is None:continue
            if (r["batch"],r["context"],r["capacity"])!=geometry:raise ValueError("Reference geometry")
            if required and base.sha(cell/"result.json") not in required:continue
            return key,cell/"result.json",dict(reused=True,path=str(cell),samples=r["samples"])
        cfg=dict(batch=b,context=c,capacity=cap,seed=7,mode="calibration",samples=40,bias=-.99,lambda_value=.8,growth=False)
        failures_by_n={}
        for cell in candidates:
            r=evidence(cell,"calibration_precision_gate_failed")
            if r is not None:failures_by_n[r["samples"]]=(cell,r)
        local=[];attempted=set(failures_by_n);queue=[n for n in (40,160,1280) if n not in attempted]
        def aligned_design(cell,result):
            with (cell / "observations.csv").open(newline="", encoding="utf-8") as observations:
                data = list(base.csv.DictReader(observations))
            periods={};means={}
            for op in ("AS","AV"):
                values=[int(x["actual_ticks"]) for x in data if x["operator"]==op]
                p=next((p for p in range(1,len(values)//3+1) if values[p:]==values[:-p]),None)
                if p is None:return None
                periods[op]=p;means[op]=sum(values[:p])/p
            combined=math.lcm(*periods.values())
            samples=4*combined*math.ceil(40/(4*combined))
            if samples in attempted or samples in queue:return None
            design=dict(registered_at=base.stamp(),source=str(cell/"observations.csv"),
                source_sha256=base.sha(cell/"observations.csv"),periods=periods,lcm=combined,
                target_samples=samples,target_quarter_length=samples//4,
                predicted_mean_ticks=means,predicted_quarter_spread_if_stationary=0.0,
                source_is_failed_calibration_not_formal_evaluation=True,
                fresh_independent_target_process=True,precision_gate=.002)
            folder=out/"period-calibration-plans";folder.mkdir(exist_ok=True)
            base.dump(folder/f"{key}-n{samples}.json",design)
            return samples
        for n,(cell,r) in sorted(failures_by_n.items(),reverse=True):
            local.append(dict(path=str(cell),status=r["status"],samples=n,reused_failed_evidence=True))
            target=aligned_design(cell,r)
            if target is not None:queue.insert(0,target);break
        while queue:
            samples=queue.pop(0)
            if samples in attempted:continue
            attempted.add(samples);cfg["samples"]=samples;name=f"reference-attempts/{key}-n{samples}"
            r=execute(name,cfg)
            local.append(dict(path=str(out/name),status=r["status"],samples=samples,reused_failed_evidence=False))
            if r["status"]=="passed":return key,out/name/"result.json",dict(reused=False,attempts=local,samples=samples)
            target=aligned_design(out/name,r)
            if target is not None:queue.insert(0,target)
        raise RuntimeError("Reference precision unresolved: "+key)
    # Ready cases take precedence over scale calibration; B2-growth calibration
    # can run concurrently with already-qualified core cases.
    queue=[];order=0
    for geo in plan["reference_geometry"]:
        heapq.heappush(queue,(0 if geo[0]<=2 else 3,order,"reference",tuple(geo)));order+=1
    active={}
    def save_state(status="running"):
        base.dump(out/"references.json",refs)
        base.dump(out/"study.json",dict(status=status,planned=len(cases),completed=len(finished),
            finished=sorted(finished),new_strategy_processes=len(new_cases),
            reused_qualified_strategy_processes=len(reuse),failures=failures,
            reference_attempts=reference_attempts,at=base.stamp()))
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        while queue or active:
            while queue and len(active)<2:
                priority,index,kind,item=heapq.heappop(queue)
                if kind=="reference":future=pool.submit(reference_job,item)
                else:
                    c=item;key=f"b{c['batch']}-c{c['context']}-p{c['capacity']}"
                    if c["name"] in reuse:
                        future=pool.submit(lambda cell:json.loads((cell/"result.json").read_text()),out/"cases"/c["name"])
                    else:future=pool.submit(execute,"cases/"+c["name"],c,Path(refs[key]))
                active[future]=(kind,item)
            done,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
            for future in done:
                kind,item=active.pop(future)
                try:
                    r=future.result()
                    if kind=="reference":
                        key,path,info=r;refs[key]=str(path);reference_attempts.append(dict(key=key,**info))
                        b,c,cap=item
                        for cfg in cases:
                            if (cfg["batch"],cfg["context"],cfg["capacity"])==item:
                                heapq.heappush(queue,(1 if cfg["tag"]!="scale" else 4,order,"case",cfg));order+=1
                    else:
                        if r["status"]!="passed":raise RuntimeError(r["status"])
                        finished.append(item["name"])
                        if item["name"] not in reuse:new_cases.append(item["name"])
                except Exception as error:
                    failures.append(dict(kind=kind,item=item,error=str(error)))
                save_state()
    after=guard()
    changed={k:dict(before=v,after=after.get(k)) for k,v in frozen.items() if after.get(k)!=v}
    status="passed" if not failures and not changed and len(finished)==len(cases) else "incomplete"
    save_state(status)
    base.dump(out/"validation-summary.json",dict(status=status,changed_runtime_files=changed,
        completed=len(finished),planned=len(cases),reused_cases=reuse,cache_qualification_sha256=base.sha(qualification),
        actual_new_strategy_processes=len(new_cases),all_current_cache_audits_required=True,
        original_interrupted_study_preserved=True))
    if status!="passed":raise RuntimeError("Replacement collection incomplete")
if __name__=="__main__":main()
