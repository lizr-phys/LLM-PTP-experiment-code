#!/usr/bin/env python3
"""Frozen replacement collection with qualified deterministic DLA cost caching."""
import argparse,ast,concurrent.futures as cf,heapq,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
import run_r2c2_closedloop as base
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--resume",action="store_true")
    a=p.parse_args();out=Path(a.output).resolve();old=ROOT/"results/r2c2-closedloop-20261029"
    if not out.is_relative_to(ROOT/"results") or out==old:raise ValueError("New project results directory required")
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
                  "scripts/run_r2c2_closedloop_cached.py"):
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
        cell=old/"cases"/c["name"];r=evidence(cell)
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
        interruption_evidence=str(old/"interruption.json"),changed_experimental_parameters=False,
        change="Host-only deterministic DLA profile cache; each actual PIM operation and simulated cost retained",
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
    (out/"cases").mkdir(exist_ok=True)
    for name,rec in reuse.items():
        target=out/"cases"/name
        if not target.exists():target.symlink_to(rec["path"],target_is_directory=True)
        elif target.resolve()!=Path(rec["path"]).resolve():raise ValueError("Reuse link differs")
    node=next(n for n in ast.walk(ast.parse((ROOT/"scripts/run_r2c2_closedloop.py").read_text()))
              if isinstance(n,ast.FunctionDef) and n.name=="execute")
    source=ast.unparse(node).replace("configs/gem5/r2c2_closedloop.py","configs/gem5/r2c2_closedloop_cached.py")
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
            base.dump(recpath,rec)
        return r
    refs={};failures=[];finished=[];reference_attempts=[];new_cases=[]
    def reference_job(geometry):
        b,c,cap=geometry;key=f"b{b}-c{c}-p{cap}"
        for prefix in ("reference-recovery","reference"):
            cell=old/prefix/key;r=evidence(cell)
            if r is not None:
                if (r["batch"],r["context"],r["capacity"])!=geometry:raise ValueError("Reference geometry")
                return key,cell/"result.json",dict(reused=True,path=str(cell),samples=r["samples"])
        cfg=dict(batch=b,context=c,capacity=cap,seed=7,mode="calibration",samples=40,
                 bias=-.99,lambda_value=.8,growth=False)
        local=[]
        for samples in (40,160,1280):
            prefix="reference" if samples==40 else "reference-recovery"
            cell=old/prefix/key if samples in (40,160) else None
            prior=evidence(cell,"calibration_precision_gate_failed") if cell else None
            if prior is not None and prior["samples"]==samples:
                local.append(dict(path=str(cell),status=prior["status"],samples=samples,reused_failed_evidence=True))
                continue
            cfg["samples"]=samples;name=f"reference-attempts/{key}-n{samples}"
            r=execute(name,cfg)
            local.append(dict(path=str(out/name),status=r["status"],samples=samples,reused_failed_evidence=False))
            if r["status"]=="passed":return key,out/name/"result.json",dict(reused=False,attempts=local,samples=samples)
        raise RuntimeError("Reference precision unresolved after1280: "+key)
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
