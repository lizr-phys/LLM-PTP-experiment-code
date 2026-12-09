#!/usr/bin/env python3
"""Independent evidence reconstruction, theory comparison, and scientific figures."""
import argparse,csv,json,math,sys,hashlib,datetime as dt
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src")]
import numpy as np
class EMAFeedback:
    """Independent closed-form audit; never calls the production EMA class."""
    def __init__(self,smoothing,window=8,initial=1.0):
        self.lam=float(smoothing);self.window=int(window);self.initial=float(initial)
        self.eta=self.initial;self.observations=0;self.updates=0;self.ratios=[];self.means=[]
    def observe(self,actual,predicted):
        self.observations+=1;self.ratios.append(float(actual)/float(predicted))
        if len(self.ratios)>=self.window:
            self.means.append(math.fsum(self.ratios[-self.window:])/self.window)
            self.updates=len(self.means);n=self.updates
            self.eta=self.lam**n*self.initial+(1-self.lam)*math.fsum(
                self.lam**(n-1-j)*m for j,m in enumerate(self.means))
        return self.eta

from paise.r2c2_grid import sha,dump,write_csv
from paise.hardware import Hardware
def readcsv(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def value(x):return None if x in ("",None) else float(x)
def initial(c):return 1/(1+c["bias"]) if c["mode"]=="calibrated" else 1.
def confirmation(rows):
    eligible=[r for r in rows if int(r["update"])>0 and r["resource"]=="pim"]
    streak=0;hit=None
    for r in eligible:
        e=abs(float(r["reference_error"]))
        streak=streak+1 if e<=.01+1e-12 else 0
        if streak>=8:hit=int(r["update"]);break
    return hit
def analyze(out,partial=False):
    plan=json.loads((out/"plan.json").read_text());manifest=[];cases=[];ops=[];pairs=[];fail=[];step_theory=[];used_cache={};calibration_checks=0
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    state=json.loads((out/"study.json").read_text()) if (out/"study.json").exists() else {}
    if not partial and state.get("status")!="passed":raise ValueError("Collection not complete")
    references=json.loads((out/"references.json").read_text()) if (out/"references.json").exists() else {}
    if not references:
        for b,c,cap in plan["reference_geometry"]:
            key=f"b{b}-c{c}-p{cap}"
            for prefix in ("reference-recovery","reference"):
                p=out/prefix/key/"result.json"
                if p.exists() and json.loads(p.read_text()).get("status")=="passed":
                    references[key]=str(p);break
    calibration_rows=[]
    for key,file in sorted(references.items()):
        reference=Path(file);cal=json.loads(reference.read_text());execution=json.loads((reference.parent/"execution.json").read_text())
        if cal["status"]!="passed" or execution.get("exit_code")!=0:raise ValueError("Unqualified reference")
        if sha(reference)!=execution["result_sha256"]:raise ValueError("Reference receipt changed")
        for name in ("observations.csv","steps.csv","events.jsonl"):
            if sha(reference.parent/name)!=execution.get(name.replace(".","_")+"_sha256"):
                raise ValueError("Reference raw evidence changed")
        if cal["checks"].get("pim_bitwise")!=2*(cal["samples"]+cal["warmup"]) or cal["checks"].get("gpu_numerical",0):
            raise ValueError("Calibration numerical coverage")
        calibration_checks+=cal["checks"]["pim_bitwise"]
        if cal["hardware_sha256"]!=sha(ROOT/"configs/hardware/gpu_trace_512.json"):raise ValueError("Calibration hardware changed")
        if "r2c2_closedloop_cached.py" in " ".join(execution["argv"]):
            audit=reference.parent/"m5out/dla-cache-audit.json"
            if sha(audit)!=execution.get("dla_cache_audit_sha256"):raise ValueError("Calibration cache audit changed")
            directory=Path(execution["environment"]["PAISE_DLA_PROFILE_CACHE"])
            for cachekey,h in json.loads(audit.read_text())["files"].items():used_cache[str(directory/(cachekey+".json"))]=h
        raw=readcsv(reference.parent/"observations.csv")
        for op in ("AS","AV"):
            values=[int(r["actual_ticks"]) for r in raw if r["operator"]==op]
            if len(values)!=cal["samples"]:raise ValueError("Reference samples")
            mean=math.fsum(values)/len(values);quarters=[float(np.mean(v)) for v in np.array_split(values,4)]
            spread=(max(quarters)-min(quarters))/mean
            if abs(mean-cal["means_ticks"][op])>1e-7 or abs(spread-cal["quarter_relative_spread"][op])>1e-12:raise ValueError("Reference reconstruction")
            if spread>.002+1e-14:raise ValueError("Reference precision gate")
            calibration_rows.append(dict(geometry=key,batch=cal["batch"],context=cal["context"],capacity=cal["capacity"],operator=op,
                samples=cal["samples"],mean_ticks=mean,quarter_relative_spread=spread,precision_gate=.002,
                reference=str(reference),reference_sha256=sha(reference)))
    provenance=json.loads((out/"provenance-before.json").read_text())
    meta=provenance["inputs"];input_sha={r["seed"]:r["sha256"] for r in meta}
    for r in meta:
        if sha(r["path"])!=r["sha256"]:raise ValueError("Input fixture changed")
    if not partial:
        for n,h in provenance["guard"].items():
            if sha(ROOT/n)!=h:raise ValueError("Runtime guard changed: "+n)
    for c in plan["cases"]:
        folder=out/"cases"/c["name"]
        if not (folder/"result.json").exists():
            if partial:continue
            raise ValueError("Missing case "+c["name"])
        result=json.loads((folder/"result.json").read_text())
        rec=json.loads((folder/"execution.json").read_text())
        if rec.get("exit_code")!=0 or result["status"]!="passed":
            fail.append(c["name"]);continue
        if result["input_sha256"]!=input_sha[c["seed"]] or rec["input_sha256"]!=input_sha[c["seed"]]:
            raise ValueError("Case input provenance mismatch")
        if "r2c2_closedloop_cached.py" in " ".join(rec["argv"]):
            auditpath=folder/"m5out/dla-cache-audit.json"
            if sha(auditpath)!=rec.get("dla_cache_audit_sha256"):raise ValueError("Cache audit changed")
            audit=json.loads(auditpath.read_text());directory=Path(rec["environment"]["PAISE_DLA_PROFILE_CACHE"])
            for key,h in audit["files"].items():
                cachefile=str(directory/(key+".json"))
                if cachefile in used_cache and used_cache[cachefile]!=h:raise ValueError("Inconsistent cached profile")
                used_cache[cachefile]=h
        for name in ("result.json","observations.csv","steps.csv","events.jsonl","theory-before-sampling.json"):
            expected=rec.get("result_sha256") if name=="result.json" else rec.get(name.replace(".","_")+"_sha256")
            if sha(folder/name)!=expected:raise ValueError("Evidence changed: "+str(folder/name))
            manifest.append(dict(path=str((folder/name).relative_to(out)),sha256=expected,bytes=(folder/name).stat().st_size))
        raw=readcsv(folder/"observations.csv");steps=readcsv(folder/"steps.csv")
        if len(raw)!=2*c["samples"] or len(steps)!=c["samples"]:raise ValueError("Row coverage")
        key=f"b{c['batch']}-c{c['context']}-p{c['capacity']}"
        refpath=Path(references[key]);cal=json.loads(refpath.read_text())
        calsteps=readcsv(refpath.parent/"steps.csv")
        if sha(refpath)!=result["reference_sha256"]:raise ValueError("Reference changed")
        maintenance=float(np.mean([float(x["maintenance_ticks"]) for x in calsteps]))
        bystep=defaultdict(list)
        for r in raw:bystep[int(r["step"])].append(r)
        total=sum(int(x["total_ticks"]) for x in steps)
        if total!=result["formal_ticks"]:raise ValueError("Bad total")
        for step in steps:
            i=int(step["step"]);timed=sum(int(x["actual_ticks"]) for x in bystep[i])
            if timed+int(step["maintenance_ticks"])+int(step["softmax_scale_ticks"])!=int(step["total_ticks"]):
                raise ValueError("Step component mismatch")
        event_sum=0;end=None;first_tick=None;kernel_events=0;gpu_operator_events=0
        with (folder/"events.jsonl").open() as f:
            for line in f:
                e=json.loads(line)
                if first_tick is None:first_tick=e["start_tick"]
                kernel_events+=e["category"]=="pim_compute"
                gpu_operator_events+=e["category"]=="gpu_compute" and e["name"] in ("attention_scores","attention_values")
                if end is not None and e["start_tick"]!=end:raise ValueError("Event gap/overlap")
                if e["end_tick"]-e["start_tick"]!=e["duration_ticks"]:raise ValueError("Event duration")
                event_sum+=e["duration_ticks"];end=e["end_tick"]
        if event_sum!=total:raise ValueError("Exclusive timeline")
        actual_pim=sum(r["resource"]=="pim" for r in raw);actual_gpu=len(raw)-actual_pim
        if kernel_events!=actual_pim or gpu_operator_events!=actual_gpu:raise ValueError("Selected device/event coverage mismatch")
        if result["checks"].get("pim_bitwise",0)!=actual_pim+2*result["warmup"]:raise ValueError("PIM check coverage")
        if result["checks"].get("gpu_numerical",0)!=actual_gpu:raise ValueError("GPU check coverage")
        warmup_ticks=first_tick-result["initialization_ticks"]
        if warmup_ticks<0:raise ValueError("Initialization prefix")
        with (refpath.parent/"events.jsonl").open() as f:calprefix=json.loads(next(f))["start_tick"]
        ideal_operator=0.;max_residual=0.;theory_paths={}
        for op in ("AS","AV"):
            rr=[r for r in raw if r["operator"]==op]
            fb=EMAFeedback(c["lambda_value"],8,initial(c))
            ideal=EMAFeedback(c["lambda_value"],8,initial(c))
            prediction=[];actual_first=None;ideal_first=None;eta_forecast_error=0.;path_mismatch_steps=[]
            observed_switches=0;prev=None;noise_max=0.
            for r in rr:
                step=int(r["step"]);p=float(r["predicted_ticks"]);g=int(r["gpu_cost_ticks"])
                before=float(r["eta_before"])
                residual=abs(before-fb.eta);max_residual=max(max_residual,residual)
                expected="pim" if fb.eta*p<g else "gpu"
                if expected!=r["resource"]:raise ValueError("Placement not controlled by recorded eta")
                if prev is not None and r["resource"]!=prev:observed_switches+=1
                prev=r["resource"]
                if r["resource"]=="gpu" and actual_first is None:actual_first=step
                ideal_resource="pim" if ideal.eta*p<g else "gpu"
                eta_forecast_error=max(eta_forecast_error,abs(before-ideal.eta))
                if ideal_resource!=r["resource"]:path_mismatch_steps.append(step)
                if ideal_resource=="gpu" and ideal_first is None:ideal_first=step
                mu=p/(1+c["bias"])
                ideal_operator+=mu if ideal_resource=="pim" else g
                prediction.append(dict(step=step,eta_before=ideal.eta,resource=ideal_resource,ideal_operator_ticks=mu if ideal_resource=="pim" else g))
                if r["resource"]=="pim":
                    noise_max=max(noise_max,abs(float(r["actual_ticks"])/mu-1))
                    if c["mode"]!="fixed":fb.observe(float(r["actual_ticks"]),p)
                if ideal_resource=="pim" and c["mode"]!="fixed":ideal.observe(mu,p)
                max_residual=max(max_residual,abs(fb.eta-float(r["eta_after"])))
                if fb.updates!=int(r["update"]) or fb.observations!=int(r["pim_observations"]):raise ValueError("Feedback count mismatch")
                prediction[-1].update(eta_after=ideal.eta,update=ideal.updates)
                eta_forecast_error=max(eta_forecast_error,abs(fb.eta-ideal.eta))
            actual_ticks=sum(int(r["actual_ticks"]) for r in rr)
            theory_ticks=sum((float(r["predicted_ticks"])/(1+c["bias"]) if p["resource"]=="pim"
                              else int(r["gpu_cost_ticks"])) for r,p in zip(rr,prediction))
            theory_paths[op]=prediction
            error0=abs(initial(c)*(1+c["bias"])-1);n=1 if error0<=.01 else max(1,math.ceil(math.log(.01/error0)/math.log(c["lambda_value"])-1e-12))
            ops.append(dict(case=c["name"],tag=c["tag"],batch=c["batch"],context=c["context"],
                capacity=c["capacity"],seed=c["seed"],mode=c["mode"],lambda_value=c["lambda_value"],
                controlled_bias=c["bias"],operator=op,actual_first_gpu=actual_first,
                ideal_first_gpu=ideal_first,first_gpu_difference=None if actual_first is None or ideal_first is None else actual_first-ideal_first,
                initial_prediction_error_vs_reference=error0,
                initial_prediction_within_1pct=error0<=.01+1e-12,
                ideal_uninterrupted_PIM_confirmed_updates=None if c["mode"]=="fixed" else n+7,
                actual_confirmed_PIM_updates=confirmation(rr),actual_PIM_completions=sum(r["resource"]=="pim" for r in rr),
                feedback_consumed_PIM_observations=fb.observations,reference_ratio_q=1/(1+c["bias"]),
                initial_device_boundary_eta=float(rr[0]["gpu_cost_ticks"])/float(rr[0]["predicted_ticks"]),
                initial_GPU_over_PIM_reference_cost=float(rr[0]["gpu_cost_ticks"])/(float(rr[0]["predicted_ticks"])/(1+c["bias"])),
                completed_updates=fb.updates,final_eta=fb.eta,
                final_error_vs_independent_model=fb.eta*(1+c["bias"])-1,
                ideal_final_eta=ideal.eta,ideal_completed_updates=ideal.updates,
                full_path_mismatch_count=len(path_mismatch_steps),full_path_mismatch_steps=",".join(map(str,path_mismatch_steps)),
                max_abs_eta_independent_forecast_error=eta_forecast_error,
                final_eta_independent_forecast_error=fb.eta-ideal.eta,
                final_relative_prediction_error_difference=(fb.eta-ideal.eta)*(1+c["bias"]),
                actual_operator_ticks=actual_ticks,ideal_operator_ticks=theory_ticks,
                relative_operator_prediction_error=actual_ticks/theory_ticks-1,
                observed_device_switches=observed_switches,selected_PIM_relative_disturbance_max=noise_max))
        ideal_total=ideal_operator
        for step in steps:
            s=int(step["context"]);elements=c["batch"]*12*s
            ideal_total+=maintenance
            ideal_total+=hw.elementwise("attention_scale",elements,c["batch"]*12,s).upper_ticks
            ideal_total+=hw.elementwise("softmax",elements,c["batch"]*12,s).upper_ticks
        for i,step in enumerate(steps):
            context=int(step["context"]);elements=c["batch"]*12*context
            soft=(hw.elementwise("attention_scale",elements,c["batch"]*12,context).upper_ticks+
                  hw.elementwise("softmax",elements,c["batch"]*12,context).upper_ticks)
            predicted=sum(theory_paths[op][i]["ideal_operator_ticks"] for op in ("AS","AV"))+maintenance+soft
            observed={r["operator"]:r for r in bystep[i+1]}
            step_theory.append(dict(case=c["name"],step=i+1,context=context,
                actual_AS=observed["AS"]["resource"],actual_AV=observed["AV"]["resource"],
                actual_eta_AS=float(observed["AS"]["eta_after"]),actual_eta_AV=float(observed["AV"]["eta_after"]),
                device_mismatch_AS=observed["AS"]["resource"]!=theory_paths["AS"][i]["resource"],
                device_mismatch_AV=observed["AV"]["resource"]!=theory_paths["AV"][i]["resource"],
                ideal_total_ticks=predicted,actual_total_ticks=int(step["total_ticks"]),
                relative_prediction_error=int(step["total_ticks"])/predicted-1,
                ideal_AS=theory_paths["AS"][i]["resource"],ideal_AV=theory_paths["AV"][i]["resource"],
                ideal_eta_AS=theory_paths["AS"][i]["eta_after"],ideal_eta_AV=theory_paths["AV"][i]["eta_after"]))
        parts={k:sum(int(x[k]) for x in steps) for k in ("maintenance_ticks","softmax_scale_ticks")}
        row=dict(case=c["name"],tag=c["tag"],batch=c["batch"],context=c["context"],capacity=c["capacity"],
            seed=c["seed"],mode=c["mode"],lambda_value=c["lambda_value"],controlled_bias=c["bias"],
            growth=c["growth"],samples=c["samples"],actual_ticks=total,actual_ms=total/hw.tick_hz*1000,
            initialization_ticks=result["initialization_ticks"],warmup_ticks=warmup_ticks,
            inclusive_actual_ticks=first_tick+total,inclusive_theory_ticks=calprefix+ideal_total,
            inclusive_relative_prediction_error=(first_tick+total)/(calprefix+ideal_total)-1,ideal_total_ticks=ideal_total,
            relative_total_prediction_error=total/ideal_total-1,
            full_operator_path_mismatch_count=sum(x["full_path_mismatch_count"] for x in ops[-2:]),
            max_abs_eta_independent_forecast_error=max(x["max_abs_eta_independent_forecast_error"] for x in ops[-2:]),
            max_feedback_reconstruction_residual=max_residual,
            pim_bitwise_checks=result["checks"].get("pim_bitwise",0),
            gpu_numerical_checks=result["checks"].get("gpu_numerical",0),
            actual_PIM_selected=sum(r["resource"]=="pim" for r in raw),**parts)
        cases.append(row)
    for file,h in used_cache.items():
        if sha(file)!=h:raise ValueError("Used cache file changed")
    if any(c["max_feedback_reconstruction_residual"]>1e-10 for c in cases):
        raise ValueError("Independent closed-form EMA residual exceeds1e-10")
    grouped=defaultdict(dict)
    for r in cases:
        k=tuple(r[x] for x in ("tag","batch","context","capacity","seed","lambda_value","controlled_bias","growth","samples"))
        grouped[k][r["mode"]]=r
    for k,group in grouped.items():
        if "fixed" not in group:continue
        fixed=group["fixed"]
        for mode in ("online","calibrated"):
            if mode not in group:continue
            r=group[mode];saved=fixed["actual_ticks"]-r["actual_ticks"]
            pairs.append(dict(tag=r["tag"],batch=r["batch"],context=r["context"],seed=r["seed"],
                lambda_value=r["lambda_value"],controlled_bias=r["controlled_bias"],growth=r["growth"],mode=mode,
                actual_speedup=fixed["actual_ticks"]/r["actual_ticks"],
                inclusive_initialization_warmup_speedup=fixed["inclusive_actual_ticks"]/r["inclusive_actual_ticks"],absolute_saved_ticks=saved,
                saved_ms=saved/hw.tick_hz*1000,
                modeled_speedup=fixed["ideal_total_ticks"]/r["ideal_total_ticks"],
                break_even_extra_ticks_per_operator_decision=saved/(2*r["samples"]),
                break_even_extra_ns_per_operator_decision=saved/(2*r["samples"])/hw.tick_hz*1e9,
                fixed_case=fixed["case"],comparison_case=r["case"]))
    diagnostics=[]
    for pair in pairs:
        fixed=readcsv(out/"cases"/pair["fixed_case"]/"steps.csv")
        other=readcsv(out/"cases"/pair["comparison_case"]/"steps.csv")
        fr=readcsv(out/"cases"/pair["fixed_case"]/"observations.csv")
        rr=readcsv(out/"cases"/pair["comparison_case"]/"observations.csv")
        ft={(int(r["step"]),r["operator"]):r["resource"] for r in fr}
        ot={(int(r["step"]),r["operator"]):r["resource"] for r in rr}
        total_f=0;total_a=0;old_s=None;max_identity=0.;disagree=[];savings=[]
        for f,a in zip(fixed,other):
            i=int(f["step"]);fstep=int(f["total_ticks"]);astep=int(a["total_ticks"])
            old_a=total_a;total_f+=fstep;total_a+=astep;now_s=total_f/total_a
            if old_s is not None:
                reconstructed=(old_a*old_s+astep*(fstep/astep))/(old_a+astep)
                max_identity=max(max_identity,abs(now_s-reconstructed))
            old_s=now_s;savings.append(fstep-astep)
            disagree.append(sum(ft[(i,o)]!=ot[(i,o)] for o in ("AS","AV"))/2)
        diagnostics.append(dict(fixed_case=pair["fixed_case"],comparison_case=pair["comparison_case"],
            tag=pair["tag"],batch=pair["batch"],context=pair["context"],seed=pair["seed"],
            lambda_value=pair["lambda_value"],bias=pair["controlled_bias"],mode=pair["mode"],
            initial_step_speedup=int(fixed[0]["total_ticks"])/int(other[0]["total_ticks"]),
            final_cumulative_speedup=total_f/total_a,
            last16_mean_absolute_saving_ticks=float(np.mean(savings[-16:])),
            last16_device_disagreement_fraction=float(np.mean(disagree[-16:])),
            cumulative_speedup_identity_max_residual=max_identity,
            last16_mean_saving_is_exactly_zero=abs(float(np.mean(savings[-16:])))<1e-12))
    period_comparison=[]
    period_file=out/"reference-period-theory-before-finish.json"
    period_key="b2-c128-p256"
    if period_file.exists() and period_key in references:
        forecast=json.loads(period_file.read_text());reference=Path(references[period_key])
        actual=json.loads(reference.read_text());data=readcsv(reference.parent/"observations.csv")
        for op in ("AS","AV"):
            predicted=forecast["predictions"][op]
            a=np.array([int(r["actual_ticks"]) for r in data if r["operator"]==op],dtype=np.int64)
            target=np.resize(np.array(predicted["cycle_ticks"],dtype=np.int64),len(a))
            period_comparison.append(dict(operator=op,samples=len(a),period=predicted["period"],
                predicted_mean_ticks=predicted["predicted_mean_ticks"],actual_mean_ticks=actual["means_ticks"][op],
                predicted_quarter_relative_spread=predicted["predicted_quarter_relative_spread"],
                actual_quarter_relative_spread=actual["quarter_relative_spread"][op],
                max_sample_forecast_error_ticks=int(np.max(np.abs(a-target))),
                prediction_registered_during_collection=True,target_data_used_to_fit=False))
    aligned_comparison=[]
    design_roots=[out]+[Path(x) for x in plan.get("source_studies",[])]
    design_files=sorted({f for root in design_roots for f in (root/"period-calibration-plans").glob("*.json")})
    for planfile in design_files:
        design=json.loads(planfile.read_text());cell=planfile.parent.parent/"reference-attempts"/planfile.stem
        receipt_path=cell/"execution.json"
        if not receipt_path.exists():continue
        receipt=json.loads(receipt_path.read_text())
        if receipt.get("exit_code") not in (0,1):continue
        result=json.loads((cell/"result.json").read_text())
        if sha(design["source"])!=design["source_sha256"] or sha(cell/"result.json")!=receipt["result_sha256"]:
            raise ValueError("Period design source/target changed")
        if dt.datetime.fromisoformat(design["registered_at"])>=dt.datetime.fromisoformat(receipt["started_at"]):
            raise ValueError("Period forecast was not registered before target execution")
        source=readcsv(design["source"]);target=readcsv(cell/"observations.csv")
        if sha(cell/"observations.csv")!=receipt["observations_csv_sha256"]:raise ValueError("Period target raw changed")
        for op in ("AS","AV"):
            p=design["periods"][op];old=[int(r["actual_ticks"]) for r in source if r["operator"]==op]
            actual=[int(r["actual_ticks"]) for r in target if r["operator"]==op]
            expected=np.resize(np.array(old[:p],dtype=np.int64),len(actual))
            aligned_comparison.append(dict(design=planfile.name,operator=op,period=p,lcm=design["lcm"],
                target_samples=design["target_samples"],actual_samples=len(actual),target_status=result["status"],
                predicted_mean_ticks=design["predicted_mean_ticks"][op],actual_mean_ticks=result["means_ticks"][op],
                mean_relative_error=result["means_ticks"][op]/design["predicted_mean_ticks"][op]-1,
                predicted_quarter_relative_spread=design["predicted_quarter_spread_if_stationary"],
                actual_quarter_relative_spread=result["quarter_relative_spread"][op],
                max_sample_forecast_error_ticks=int(np.max(np.abs(np.array(actual,dtype=np.int64)-expected))),
                registered_before_target_started=True,target_data_used_to_fit=False,
                design_sha256=sha(planfile),target_result_sha256=sha(cell/"result.json")))
    derived=out/("preview" if partial else "derived");derived.mkdir(parents=True,exist_ok=True)
    write_csv(derived/"full-period-calibration-comparison.csv",aligned_comparison)
    write_csv(derived/"calibration-summary.csv",calibration_rows);write_csv(derived/"calibration-period-theory-comparison.csv",period_comparison);write_csv(derived/"fig7-trend-diagnostics.csv",diagnostics);write_csv(derived/"per-step-theory.csv",step_theory);write_csv(derived/"case-summary.csv",cases);write_csv(derived/"operator-theory-comparison.csv",ops)
    write_csv(derived/"paired-performance.csv",pairs);dump(derived/"raw-evidence-manifest.json",manifest)
    report=dict(generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),analysis_source_sha256=sha(Path(__file__)),status="partial" if partial else "passed",planned_cases=len(plan["cases"]),
        completed_cases=len(cases),operator_endpoints=len(ops),paired_performance_rows=len(pairs),
        source_sampling="core/growth3 independent token contexts, scale1; policies share inputs but use separate actual simulators",
        max_feedback_residual=max((x["max_feedback_reconstruction_residual"] for x in cases),default=0),
        complete_operator_decisions=sum(2*c["samples"] for c in cases),
        complete_path_theory_mismatches=sum(x["full_path_mismatch_count"] for x in ops),
        cases_with_path_theory_mismatch=sum(c["full_operator_path_mismatch_count"]>0 for c in cases),
        max_abs_eta_independent_forecast_error=max((x["max_abs_eta_independent_forecast_error"] for x in ops),default=0),
        first_switch_theory_mismatches=sum(x["actual_first_gpu"]!=x["ideal_first_gpu"] for x in ops),
        informative_online_switch_endpoints=sum(x["mode"]=="online" and x["actual_first_gpu"] is not None and x["actual_first_gpu"]>1 for x in ops),
        max_abs_total_theory_relative_error=max((abs(c["relative_total_prediction_error"]) for c in cases),default=0),
        qualified_reference_processes=len(references),qualified_reference_pim_checks=calibration_checks,
        aligned_calibration_forecast_endpoints=len(aligned_comparison),
        aligned_calibration_max_sample_error_ticks=max((x["max_sample_forecast_error_ticks"] for x in aligned_comparison),default=None),
        calibration_period_forecast_endpoints=len(period_comparison),
        calibration_period_forecast_max_error_ticks=max((p["max_sample_forecast_error_ticks"] for p in period_comparison),default=None),
        pim_bitwise_checks=sum(x["pim_bitwise_checks"] for x in cases),
        gpu_numerical_checks=sum(x["gpu_numerical_checks"] for x in cases),
        incomplete_or_failed=fail,source_scope="one pretrained GPT2 layer0 fragment, not original Fig7 reproduction",
        scheduler_device_overhead_included=False,
        measured_disturbance_reconstruction_is_algebraic_consistency=True,
        total_theory="independent calibrated PIM operator + known GPU model + reference mean maintenance; serialized timeline",
        all_completed_cases_have_theory_comparison=True,
        input_states_observed={tag:sorted({c["seed"] for c in cases if c["tag"]==tag}) for tag in {c["tag"] for c in cases}})
    plots(out,derived,cases,ops,pairs,partial)
    write_report(derived,report,cases,ops,pairs)
    dump(derived/"analysis.json",report)
    return report

def plots(out,derived,cases,ops,pairs,partial):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    matplotlib.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
        "axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,"legend.frameon":False})
    exports=[];qa=[]
    def save(fig,name):
        fig.canvas.draw()
        for ext in ("png","svg","pdf"):
            p=derived/(name+"."+ext);fig.savefig(p,dpi=300)
            exports.append(dict(path=p.name,sha256=sha(p),bytes=p.stat().st_size))
        from matplotlib.text import Text
        canvas=fig.bbox;renderer=fig.canvas.get_renderer();outside=[];undrawn=set()
        for ax in fig.axes:
            for axis in [ax.xaxis,ax.yaxis]+([ax.zaxis] if hasattr(ax,"zaxis") else []):
                lower,upper=sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                    if not lower<=tick.get_loc()<=upper:undrawn.update((id(tick.label1),id(tick.label2)))
        for item in fig.findobj(match=Text):
            if id(item) in undrawn or not item.get_visible() or not item.get_text():continue
            box=item.get_window_extent(renderer)
            if box.x0<canvas.x0-2 or box.y0<canvas.y0-2 or box.x1>canvas.x1+2 or box.y1>canvas.y1+2:
                outside.append(item.get_text())
        qa.append(dict(figure=name,axes=len(fig.axes),rendered=True,text_outside_canvas=outside))
        plt.close(fig)
    # Primary mechanism: measured selection and incomplete parameter convergence.
    selected=[r for r in cases if r["tag"] in ("core","pilot") and r["batch"]==1 and r["seed"]==7 and r["mode"]=="online"]
    if selected:
        fig,axes=plt.subplots(2,2,figsize=(7.1,4.8),layout="constrained")
        colors={.7:"#3F6D9A",.8:"#B66045",.9:"#7D7A51"}
        for c in selected:
            rr=readcsv(out/"cases"/c["case"]/"observations.csv");lam=c["lambda_value"]
            for j,op in enumerate(("AS","AV")):
                r=[x for x in rr if x["operator"]==op];x=[int(a["step"]) for a in r]
                eta=[float(a["eta_before"]) for a in r]
                axes[0,j].plot(x,eta,label=f"lambda={lam:.1f}",color=colors[lam],lw=1.3)
                axes[1,j].plot(x,[abs(float(a["reference_error"])) for a in r],color=colors[lam],lw=1.3)
                ideal=EMAFeedback(lam,8,1.0);trajectory=[];errors=[]
                for row in r:
                    trajectory.append(ideal.eta)
                    p0=float(row["predicted_ticks"]);gpu=float(row["gpu_cost_ticks"])
                    if ideal.eta*p0<gpu:ideal.observe(p0/(1+c["controlled_bias"]),p0)
                    errors.append(abs(ideal.eta*(1+c["controlled_bias"])-1))
                indices=list(range(0,len(x),8))+[len(x)-1]
                axes[0,j].plot([x[i] for i in indices],[trajectory[i] for i in indices],"o",mfc="white",ms=3,mec=colors[lam],mew=.8)
                axes[1,j].plot([x[i] for i in indices],[errors[i] for i in indices],"o",mfc="white",ms=3,mec=colors[lam],mew=.8)
                if lam==.8 or len(selected)==1:
                    theta=float(r[0]["gpu_cost_ticks"])/float(r[0]["predicted_ticks"])
                    axes[0,j].axhline(theta,color=".5",ls=":",lw=1,label="initial device threshold")
                    axes[0,j].axhline(1/(1+c["controlled_bias"]),color=".3",ls="--",lw=1,label="reference eta")
        for j,op in enumerate(("AS","AV")):
            axes[0,j].set(title=op,ylabel="Eta before decision",xlabel="Attention step (decision index)")
            axes[1,j].axhline(.01,color=".4",ls="--",lw=1)
            axes[1,j].set(yscale="log",ylabel="Absolute relative error vs reference",xlabel="Completed attention steps")
            axes[0,j].legend(fontsize=6)
        fig.suptitle("Device selection can change before eta converges\nControlled -99% PIM prediction error; lines: actual, circles: ideal theory",fontsize=9)
        save(fig,"decision-versus-convergence")
    # Directly measured cumulative performance, separate from original Fig7.
    if any(r["tag"]=="core" for r in cases):
        fig,axes=plt.subplots(2,2,figsize=(7.1,4.7),layout="constrained")
        for j,b in enumerate((1,2)):
            choice={r["mode"]:r for r in cases if r["tag"]=="core" and r["batch"]==b and r["seed"]==7 and r["lambda_value"]==.8}
            if len(choice)<3:
                for a in axes[:,j]:a.text(.5,.5,"Awaiting complete comparison",ha="center",transform=a.transAxes)
                continue
            all_theory=readcsv(derived/"per-step-theory.csv")
            model={m:np.cumsum([float(x["ideal_total_ticks"]) for x in all_theory if x["case"]==r["case"]]) for m,r in choice.items()}
            seq={m:np.cumsum([int(x["total_ticks"]) for x in readcsv(out/"cases"/r["case"]/"steps.csv")]) for m,r in choice.items()}
            x=np.arange(1,len(seq["fixed"])+1)
            for m,color in (("online","#3F6D9A"),("calibrated","#B66045")):
                axes[0,j].plot(x,seq["fixed"]/seq[m],color=color,label=m)
                axes[1,j].plot(x,(seq["fixed"]-seq[m])/1.2e9,color=color,label=m)
                pick=list(range(0,len(x),8))+[len(x)-1]
                axes[0,j].plot(x[pick],(model["fixed"]/model[m])[pick],"o",mfc="white",mec=color,ms=3)
                axes[1,j].plot(x[pick],((model["fixed"]-model[m])/1.2e9)[pick],"o",mfc="white",mec=color,ms=3)

            axes[0,j].axhline(1,color=".5",ls="--",lw=1)
            axes[0,j].set(title=f"Batch {b}",ylabel="Cumulative fixed / policy time",xlabel="Attention fragment step")
            axes[1,j].set(ylabel="Cumulative absolute saving (ms)",xlabel="Attention fragment step")
            axes[0,j].legend(fontsize=7)
        fig.suptitle("Matched attention fragments: lines actual, circles independent model\nlambda=0.8, seed7, controlled -99% PIM prediction error",fontsize=9)
        save(fig,"cumulative-policy-performance")
    scales=[p for p in pairs if p["tag"]=="scale" and p["mode"]=="online"]
    if scales:
        bs=(4,8,16,32);cs=(128,512,1024)
        matrix=np.full((len(bs),len(cs)),np.nan)
        for p in scales:matrix[bs.index(p["batch"]),cs.index(p["context"])]=p["actual_speedup"]
        fig,ax=plt.subplots(figsize=(4.8,3.3),layout="constrained")
        minimum=float(np.nanmin(matrix));maximum=float(np.nanmax(matrix))
        if minimum<1:
            from matplotlib.colors import TwoSlopeNorm
            im=ax.imshow(np.ma.masked_invalid(matrix),cmap="RdBu",aspect="auto",norm=TwoSlopeNorm(vmin=minimum,vcenter=1.,vmax=max(maximum,1.0001)))
        else:im=ax.imshow(np.ma.masked_invalid(matrix),cmap="Blues",aspect="auto",vmin=1,vmax=max(maximum,1.0001))
        ax.set(xticks=range(3),xticklabels=cs,yticks=range(4),yticklabels=bs,
               xlabel="Fixed logical context (tokens)",ylabel="Batch")
        for i in range(4):
            for j in range(3):ax.text(j,i,"pending" if np.isnan(matrix[i,j]) else f"{matrix[i,j]:.2f}x",ha="center",va="center",fontsize=8,color="white" if np.isfinite(matrix[i,j]) and im.norm(matrix[i,j])>.7 else ".15")
        fig.colorbar(im,ax=ax,label="Fixed / online fragment time")
        ax.set_title("Capacity fixed at 1024 within each batch\nControlled -99% prediction error; one input state",fontsize=9)
        save(fig,"batch-context-policy-performance")
    scale_cases=[r for r in cases if r["tag"]=="scale"]
    if scale_cases:
        fig,axes=plt.subplots(1,3,figsize=(7.1,2.8),layout="constrained",sharey=True)
        colors={"fixed":".5","online":"#3F6D9A","calibrated":"#B66045"}
        for j,context in enumerate((128,512,1024)):
            for mode in ("fixed","online","calibrated"):
                rr=sorted([r for r in scale_cases if r["context"]==context and r["mode"]==mode],key=lambda r:r["batch"])
                if not rr:continue
                axes[j].plot([r["batch"] for r in rr],[r["actual_ticks"]/r["samples"]/1.2e6 for r in rr],".-",color=colors[mode],lw=1,label=mode)
                axes[j].plot([r["batch"] for r in rr],[r["ideal_total_ticks"]/r["samples"]/1.2e6 for r in rr],"o",mfc="white",mec=colors[mode],ms=3)
            axes[j].set(xscale="log",xticks=[4,8,16,32],xticklabels=[4,8,16,32],xlabel="Batch",title=f"C={context}")
            axes[j].xaxis.set_minor_locator(NullLocator())
        axes[0].set_ylabel("Whole-batch fragment latency (us)")
        legend_ax=next((a for a in reversed(axes) if a.get_legend_handles_labels()[0]),None)
        if legend_ax is not None:legend_ax.legend(fontsize=6)
        fig.suptitle("Absolute fragment cost: lines actual, circles independent model"+chr(10)+"Physical KV1024, controlled -99% error; no generated-token throughput claim",fontsize=9)
        save(fig,"batch-context-latency")
    growth=[r for r in cases if r["tag"]=="growth" and r["mode"]=="online" and r["seed"]==7]
    if growth:
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout="constrained")
        for j,b in enumerate((1,2)):
            found=[r for r in growth if r["batch"]==b]
            if not found:continue
            rr=readcsv(out/"cases"/found[0]["case"]/"observations.csv")
            for op,color in (("AS","#3F6D9A"),("AV","#B66045")):
                r=[x for x in rr if x["operator"]==op]
                axes[j].plot([int(x["context"]) for x in r],[float(x["eta_after"]) for x in r],color=color,label=op)
                theory=readcsv(derived/"per-step-theory.csv")
                tt=[t for t in theory if t["case"]==found[0]["case"]]
                indices=list(range(0,len(tt),8))+[len(tt)-1]
                axes[j].plot([int(tt[i]["context"]) for i in indices],[float(tt[i]["ideal_eta_"+op]) for i in indices],"o",mfc="white",mec=color,ms=3)

            axes[j].set(title=f"Batch {b}",xlabel="Growing logical context",ylabel="Eta after completed step")
            axes[j].legend()
        fig.suptitle("Growing-context feedback; GPU selections provide no new PIM observation",fontsize=9)
        save(fig,"growing-context-feedback")
    forecast_file=out/"reference-period-theory-before-finish.json"
    refs=json.loads((out/"references.json").read_text()) if (out/"references.json").exists() else {}
    if forecast_file.exists() and "b2-c128-p256" in refs:
        forecast=json.loads(forecast_file.read_text());reference=Path(refs["b2-c128-p256"])
        data=readcsv(reference.parent/"observations.csv");result=json.loads(reference.read_text())
        fig,axes=plt.subplots(2,2,figsize=(7.1,4.6),layout="constrained")
        for j,op in enumerate(("AS","AV")):
            prior=forecast["predictions"][op];cycle=np.array(prior["cycle_ticks"])
            actual=np.array([int(r["actual_ticks"]) for r in data if r["operator"]==op])
            predicted=np.resize(cycle,len(actual));x=np.arange(1,57)
            axes[0,j].plot(x,actual[:56]/1.2e6,color="#3F6D9A",lw=1,label="new actual run")
            axes[0,j].plot(x,predicted[:56]/1.2e6,"o",mfc="white",mec="#B66045",ms=2.5,mew=.7,label="prior-data forecast")
            axes[0,j].set(title=op,xlabel="Reference observation",ylabel="Operator latency (us)")
            observed=result["quarter_means_ticks"][op];expected=prior["predicted_quarter_means_ticks"]
            mean=float(np.mean(cycle));x=np.arange(1,5)
            axes[1,j].plot(x,100*(np.array(observed)/mean-1),"s-",color="#3F6D9A",ms=4,label="new actual run")
            axes[1,j].plot(x,100*(np.array(expected)/mean-1),"o",mfc="white",mec="#B66045",ms=3,label="prior-data forecast")
            axes[1,j].axhline(0,color=".6",lw=.7)
            axes[1,j].set(xticks=x,xlabel="Reference quarter (320 observations)",ylabel="Mean deviation from prior cycle (%)")
            axes[0,j].legend(fontsize=6)
        fig.suptitle("Exploratory period forecast from an earlier 160-observation calibration"+chr(10)+"New 1280-observation run; no target values used to fit the cycle",fontsize=9)
        save(fig,"calibration-period-forecast")
    dump(derived/"figure-exports.json",exports);dump(derived/"layout-qa.json",qa)

def write_report(derived,report,cases,ops,pairs):
    lines=["# η参与实际调度：实验与理论对照","",
      f"状态{report['status']}：{report['completed_cases']}/{report['planned_cases']}个策略条件，"
      f"{report['operator_endpoints']}个算子端点，{report['paired_performance_rows']}行性能比较。",
      "各策略独立运行gem5，相同输入构成配对；core/growth各3组输入，scale每个形状1组。前序合格条件复用不计为新增重复。","",
      "## 理论与数据校验","",
      f"- 策略进程PIM逐位核验{report['pim_bitwise_checks']}次、GPU数值核验{report['gpu_numerical_checks']}次；含各进程8步预热。",
      f"- 独立合格参考{report['qualified_reference_processes']}个进程、PIM核验{report['qualified_reference_pim_checks']}次，另行计数。",
      f"- 独立闭式展开重建EMA的最大残差{report['max_feedback_residual']:.3g}，属于代数一致性。",
      f"- 无扰动理论与实际首次GPU选择不一致的端点{report['first_switch_theory_mismatches']}个。",
      f"- 完整片段累计时间独立预测的最大相对偏差{100*report['max_abs_total_theory_relative_error']:.4f}%。",
      f"- 完整周期校准独立外推{report['aligned_calibration_forecast_endpoints']}个端点，最大逐样本差{report['aligned_calibration_max_sample_error_ticks']}tick。",
      f"- 旧160次轨迹对新1280次轨迹的探索性外推{report['calibration_period_forecast_endpoints']}个端点，最大差{report['calibration_period_forecast_max_error_ticks']}tick。登记时目标采集已开始，不称为采样前预注册。","",
      "## 核心性能：λ=0.8、seed7、受控低估99%","",
      "| batch | 策略 | 正式片段加速比 | 含初始化与预热 | 独立模型 | 节省ms | 额外开销预算ns/决策 |",
      "|---:|---|---:|---:|---:|---:|---:|"]
    for p in pairs:
        if p["tag"]=="core" and p["lambda_value"]==.8 and p["seed"]==7:
            lines.append(f"|{p['batch']}|{p['mode']}|{p['actual_speedup']:.6f}|{p['inclusive_initialization_warmup_speedup']:.6f}|"
                f"{p['modeled_speedup']:.6f}|{p['saved_ms']:.6f}|{p['break_even_extra_ns_per_operator_decision']:.3f}|")
    lines+=["","加速比为固定η策略累计时间/本策略时间。预算是收益耗尽前可承受的额外成本，并非实测反馈硬件开销。"
      "初始化与预热计入敏感性比较；独立校准仍是单独实验阶段，不能自动认为部署校准免费。","",
      "## 决策切换与预测精度","",
      "| batch | λ | 算子 | 理论首次GPU步 | 实际首次GPU步 | 有效更新 | 末尾预测误差 | 连续8次达到1% |",
      "|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in ops:
        if r["tag"]=="core" and r["seed"]==7 and r["mode"]=="online":
            hit="未确认" if r["actual_confirmed_PIM_updates"] is None else str(r["actual_confirmed_PIM_updates"])
            lines.append(f"|{r['batch']}|{r['lambda_value']:.1f}|{r['operator']}|{r['ideal_first_gpu']}|{r['actual_first_gpu']}|"
                f"{r['completed_updates']}|{100*r['final_error_vs_independent_model']:.4f}%|{hit}|")
    lines+=["","η仅在已选且已完成的PIM任务后更新。切到GPU后可能停止观测，因此决定稳定与达到预测精度必须分开。"
      "未确认保留空值，固定η策略没有EMA确认次数。补充固定PIM实验隔离估计器收敛，另见独立补充目录。","",
      "## batch与上下文","",
      "| batch | context | 策略 | 实际加速比 | 独立模型 | 含初始化与预热 |",
      "|---:|---:|---|---:|---:|---:|"]
    for p in pairs:
        if p["tag"]=="scale":
            lines.append(f"|{p['batch']}|{p['context']}|{p['mode']}|{p['actual_speedup']:.6f}|{p['modeled_speedup']:.6f}|"
                f"{p['inclusive_initialization_warmup_speedup']:.6f}|")
    lines+=["","扩展组B=4/8/16/32、C=128/512/1024、物理容量1024，每个策略32步、seed7。"
      "图中时间为一个完整batch片段，不是每请求延迟。增长组C=128—191、物理容量256、64步。","",
      "## 对审稿问题的解释","",
      "1. 连续PIM观测下，理想预测误差z_n=δλ^n。固定其他条件，初始误差绝对值越大，确认一般越慢且呈台阶变化。"
      "闭环停止观测时不能继续增加理论更新数。λ与batch的固定PIM对照用21个在线状态共享实测流，不能计作252个独立物理进程。",
      "2. 每组提供算子级、每步及完整时间理论：operator-theory-comparison.csv、per-step-theory.csv、"
      "case-summary.csv及paired-performance.csv。实测扰动代数重建与独立预测分开报告。",
      "3. fig7-trend-diagnostics.csv给出末16步节省、设备差异率和累计比值恒等式。"
      "下一步加速比低于此前累计值才使累计值下降；η不再变化本身不足以证明Fig.7下降原因。"
      "受控压力组也可能持续节省、累计收益上升，须如实报告条件差异。","",
      "## 范围与限制","",
      "- 预训练GPT2第0层AS/AV片段、随机token上下文；未完成全12层自回归生成、Llama2或语言质量评价。",
      "- GPU使用既有架构时间模型，PIM执行实际命令和内核；缺少实体GPU校准与硬件反馈成本。",
      "- 使用Algorithm1的时间量纲一致特例u=G−ηP0，未重建完整horizon和容量分配。正文η乘收益仅判断正负时不会改变决定，修稿需统一。",
      "- 所有策略维护canonical KV与驻留PIM镜像，实际费用计入每步，结论限于此驻留方案。",
      "- −99%是人为极端低估，另有−80%、0%、+80%对照，不能当作自然预测误差下的论文收益。",
      "- 硬件保留512GB/s，与稿件1TB/s不同；本轮不能声称原Fig.7或论文最终性能已复现。",
      "- 3组输入用于状态稳健性检查；确定性时序未虚构置信区间，scale单输入不支持总体统计结论。","",
      "原始轨迹、实际命令、退出码、源码/输入哈希和失败校准保留。数据完整性通过不等于审稿问题全部闭环。"]
    lines+=["","## 完整设备序列与η预测差异","",
      f"对照{report['complete_operator_decisions']}次正式算子决定，独立模型与实际设备选择不同"
      f"{report['complete_path_theory_mismatches']}次，涉及{report['cases_with_path_theory_mismatch']}个条件；"
      f"最大η轨迹预测差{report['max_abs_eta_independent_forecast_error']:.6g}。",
      "首次GPU切换一致不代表后续整条轨迹一致。接近设备边界时，PIM周期扰动或增长形状的结构预测偏差可能改变后续一次选择，"
      "进而改变可获得的PIM反馈及后续η。此处是需要解释的模型偏差，不是用实测扰动重建EMA的浮点残差。",
      "逐步实际/理论AS与AV选择、η和差异标记见per-step-theory.csv；算子级不同步数与末尾预测差见operator-theory-comparison.csv。",
      "","| 组别 | B | seed | 策略 | 不同设备决定数 | 最大η预测差 |",
      "|---|---:|---:|---|---:|---:|"]
    for c in cases:
        if c["full_operator_path_mismatch_count"]:
            lines.append(f"|{c['tag']}|{c['batch']}|{c['seed']}|{c['mode']}|{c['full_operator_path_mismatch_count']}|"
                f"{c['max_abs_eta_independent_forecast_error']:.6g}|")
    (derived/"results.md").write_text("\n".join(lines)+"\n")

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--partial",action="store_true")
    a=p.parse_args();out=Path(a.output).resolve()
    if not out.is_relative_to(ROOT/"results"):raise ValueError("Project results required")
    print(json.dumps(analyze(out,a.partial),indent=2))
if __name__=="__main__":main()
