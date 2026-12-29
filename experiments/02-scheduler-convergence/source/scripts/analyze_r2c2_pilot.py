#!/usr/bin/env python3
"""Analyze actual PIM samples and explicitly labeled controlled-bias EMA replays."""
import argparse,csv,hashlib,json,math,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.r2c2_feedback import EMAFeedback,ideal_updates,stable_span
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
    if not rows:return
    with Path(p).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]+
                     ["| "+" | ".join(str(x) for x in r)+" |" for r in rows])
def sample_rows(p):
    with p.open() as f:
        return [{k:(v if k in ("phase","operator","numerical_bitwise_passed") else int(v))
                 for k,v in row.items()} for row in csv.DictReader(f)]

def main():
    p=argparse.ArgumentParser();p.add_argument("--study-dir",required=True);a=p.parse_args()
    study_dir=Path(a.study_dir).resolve();state=read(study_dir/"study.json");plan=read(study_dir/"plan.json")
    out=study_dir/"analysis";out.mkdir(exist_ok=True)
    streams={};latency=[];provenance=[];results=[];summaries=[];trajectories=[]
    for job in state["cases"]:
        case=Path(job["directory"])
        if job["status"]!="passed":continue
        result=read(case/"result.json");results.append(result);rows=sample_rows(case/"samples.csv")
        if not result["all_checks_bitwise"]:raise ValueError("Failed numerical evidence")
        provenance.append({"path":str(case/"samples.csv"),"sha256":sha(case/"samples.csv"),
                           "result_sha256":sha(case/"result.json"),"execution_sha256":sha(case/"execution.json")})
        for op in ("AS","AV"):
            ref=[r for r in rows if r["phase"]=="reference" and r["operator"]==op]
            obs=[r for r in rows if r["phase"]=="sample" and r["operator"]==op]
            key=(job["batch"],job["context"],op);streams[key]=(ref,obs,result)
            hz=result["tick_hz"];svc=[r["pim_service_ticks"] for r in obs]
            total=[r["operator_ticks"] for r in obs];kern=[r["pim_kernel_ticks"] for r in obs]
            latency.append({"batch":key[0],"context":key[1],"operator":op,"layer":0,"samples":len(obs),
               "pim_service_mean_us":statistics.mean(svc)/hz*1e6,
               "pim_kernel_mean_us":statistics.mean(kern)/hz*1e6,
               "operator_mean_us":statistics.mean(total)/hz*1e6,
               "dla_resource_model_mean_us":statistics.mean([r["dla_resource_model_ticks"] for r in obs])/hz*1e6,
               "gpu_resource_model_us":obs[0]["gpu_resource_model_ticks"]/hz*1e6,
               "pim_service_cv_percent":statistics.stdev(svc)/statistics.mean(svc)*100,
               "operator_cv_percent":statistics.stdev(total)/statistics.mean(total)*100,
               "reference_service_us":statistics.mean([r["pim_service_ticks"] for r in ref])/hz*1e6})
            for metric in ("pim_service_ticks","operator_ticks"):
                reference=statistics.mean([r[metric] for r in ref])
                for target in (.8,1.0,1.2,1.5,2.0):
                    predicted=reference/target
                    for lam in (.7,.8,.9):
                        for window in (1,4,8):
                            feedback=EMAFeedback(lam,window);series=[]
                            for n,row in enumerate(obs,1):
                                eta=feedback.observe(row[metric],predicted)
                                entry={"batch":key[0],"context":key[1],"operator":op,"metric":metric,
                                       "target_ratio_controlled":target,"lambda":lam,"window":window,
                                       "observation":n,"update":feedback.updates,"eta":eta,
                                       "actual_ticks":row[metric],"controlled_prediction_ticks":predicted,
                                       "observed_ratio":row[metric]/predicted,
                                       "absolute_error_to_independent_reference":abs(eta-target)}
                                series.append(entry);trajectories.append(entry)
                            stable=stable_span(series,target,.01,8)
                            relative=stable_span(series,target,.01*target,8)
                            ideal=ideal_updates(lam,target,.01)
                            summaries.append({"batch":key[0],"context":key[1],"operator":op,"metric":metric,
                              "target_ratio_controlled":target,"lambda":lam,"window":window,
                              "absolute_tolerance":.01,"hold_updates":8,
                              "ideal_noiseless_updates":ideal,
                              "ideal_noiseless_first_observation":window+ideal-1 if ideal else 0,
                              **stable,"relative_1pct_first_update":relative["first_update"],
                              "final_eta":feedback.eta,"final_absolute_error":abs(feedback.eta-target),
                              "empirical_sample_ratio_mean":statistics.mean([r[metric]/predicted for r in obs]),
                              "stabilized_in_observation_budget":stable["first_update"] is not None,
                              "prediction_bias_is_controlled":True})
    transitions=[]
    for batch in (1,2):
        for op in ("AS","AV"):
            if (batch,128,op) not in streams or (batch,512,op) not in streams:continue
            ref1,old,result=streams[(batch,128,op)];ref2,new,_=streams[(batch,512,op)]
            for metric in ("pim_service_ticks","operator_ticks"):
                base=statistics.mean([r[metric] for r in ref1])
                target=statistics.mean([r[metric] for r in ref2])/base
                for lam in (.7,.8,.9):
                    f=EMAFeedback(lam,4)
                    for row in old:f.observe(row[metric],base)
                    before=f.eta;series=[];old_updates=f.updates
                    for n,row in enumerate(new,1):
                        eta=f.observe(row[metric],base)
                        series.append({"eta":eta,"update":f.updates-old_updates,"observation":n})
                    found=stable_span(series,target,.01*target,8)
                    transitions.append({"batch":batch,"operator":op,"metric":metric,"lambda":lam,"window":4,
                         "old_context":128,"new_context":512,"independent_new_ratio":target,
                         "eta_before_transition":before,**found,"final_eta":f.eta,
                         "scope":"piecewise replay of separately measured fixed contexts, not continuous generation"})
    write(out/"latency.csv",latency);write(out/"convergence.csv",summaries)
    write(out/"eta-traces.csv",trajectories);write(out/"context-transition.csv",transitions)
    full=state["status"]=="collection_completed" and len(results)==4 and state.get("core_unchanged",False)
    top={"status":"completed_mechanism_pilot" if full else "partial_mechanism_pilot",
         "case_count":len(results),"numerical_bitwise_checks":sum(r["independent_fp16_checks"] for r in results),
         "latency_streams":len(latency),"feedback_replay_configurations":len(summaries),
         "actual_samples_per_operator":plan["controls"]["samples"],
         "replay_is_not_additional_simulator_execution":True,
         "hold_updates":8,"main_tolerance":"absolute eta error <=0.01, relative 1% also exported",
         "scope":"one layer, AS/AV only; actual PIM service plus declared GPU/DLA model",
         "no_full_llm_ptp_implementation":True,"no_end_to_end_speedup_claim":True,
         "no_fig7_causal_claim":True,"core_unchanged":state.get("core_unchanged"),
         "wall_seconds":state["wall_seconds"],"git_head":plan["git_head"],
         "latency":latency,"provenance":provenance,
         "coverage":"B1/B2 x fixed context128/512; one deterministic captured input per point",
         "initialization_excluded_and_separately_recorded":True}
    dump(out/"summary.json",top)
    lines=["# R2C2 pilot results","",
      "The 2026-10-24 pilot ran gem5 and PIMSimulator on attention blocks.",
      "GPU and DLA costs use the resource model. PIM service and kernel times come from backend transactions. The experiment controls EMA prediction bias.",
      "",f"Status {top['status']}. Completed {len(results)} settings and {len(latency)} AS/AV latency streams. The run included {top['numerical_bitwise_checks']} independent FP16 checks.",
      f"Collection wall time, {state['wall_seconds']:.1f} seconds. Baseline file digests matched, {state.get('core_unchanged')}.",
      "","## 1. Measured latency","",
      "Each run covers the AS/AV block for all 12 heads in GPT-2 layer 0 at fixed context and KV capacity 1024, using the PAISE layout. After four warm-ups and eight reference observations, 64 replays use the same captured input.",
      "PIM service time covers kernels, transfers, readback and waiting. Operator time also includes modeled input and output processing. Initialization and KV updates run separately and have their own records.",
      "",table(["B","Context","Operator","PIM service (µs)","Operator total (µs)","GPU estimate (µs)","PIM service CV (%)"],
         [(r["batch"],r["context"],r["operator"],f'{r["pim_service_mean_us"]:.4f}',
           f'{r["operator_mean_us"]:.4f}',f'{r["gpu_resource_model_us"]:.4f}',
           f'{r["pim_service_cv_percent"]:.4f}') for r in latency]),
      "","## 2. Replay of η convergence","",
      "The reference averages eight independent measurements. Static prediction divides this mean by q for q = 0.8, 1.0, 1.2, 1.5 and 2.0. All settings use the same observed timings.",
      "The sweep covers λ = 0.7, 0.8 and 0.9 and r = 1, 4 and 8. Starting at η=1, each completed matching task updates the window. The first of eight updates with |η−q|≤0.01 marks onset. Confirmation follows seven updates later. A separate export uses 1% relative error.",
      "At constant q without noise, η_n=q+(1−q)λ^n. The example uses q=1.5, r=1 and PIM service time. Observed fluctuations can change the predicted counts.",
      "",table(["λ","Predicted updates without noise","Onset range across eight streams","Streams confirmed within budget"],[
          (lam,ideal_updates(lam,1.5,.01),
           (str(min(v))+"–"+str(max(v))) if v else "Not reached",f"{len(v)}/8")
          for lam in (.7,.8,.9)
          for v in [[r["first_update"] for r in summaries if r["metric"]=="pim_service_ticks"
                     and r["target_ratio_controlled"]==1.5 and r["window"]==1 and r["lambda"]==lam
                     and r["first_update"] is not None]]]),
      "","## 3. Context transition","",
      "The replay joins measured S128 and S512 segments while keeping the S128 reference prediction. This discrete transition uses r=4 and λ=0.8 and requires eight updates within 1% of the new reference ratio.",
      "",table(["B","Operator","Metric","S512/S128 reference ratio","Onset after transition (updates)"],[
          (r["batch"],r["operator"],r["metric"],f'{r["independent_new_ratio"]:.5f}',
           r["first_observation"] if r["first_observation"] is not None else "Not reached")
          for r in transitions if r["lambda"]==.8]),
      "","## 4. Scope","",
      "- The pilot measures convergence under controlled error and observed PIM variability across two batch sizes and two contexts.",
      "- The kernel scans reserved KV capacity. Longer valid contexts can leave PIM kernel work unchanged. GPU and DLA costs depend on shape.",
      "- This pilot covers the existing layout. It excludes ATU, Active/Shadow, placement changes and full-model generation. It cannot establish end-to-end speedup or the cause of the Figure 7 trend.",
      "- Updates run during analysis. Hardware costs for λ and r remain unmeasured.",
      "- The deterministic input gives no population confidence interval. Additional layers, seeds, larger batches, Llama and contexts above 4K lie outside the pilot.",
      "","## 5. Files","",
      "- latency.csv gives times and variability by operating point.",
      "- convergence.csv reports counts by bias, lambda and window. Blanks indicate no confirmation within budget.",
      "- eta-traces.csv gives η, predictions and observed ratios for each update.",
      "- context-transition.csv contains the segmented context replay.",
      "- summary.json records source digests, completed cases and aggregate results.",
      "- Each case retains samples.csv, operators.csv, result.json, stdout.log, execution.json and memory.json for raw samples, exclusive events, numerical checks and execution details."]
    (out/"preliminary-results.md").write_text("\n".join(lines)+"\n")
    print("R2C2_ANALYSIS",json.dumps({k:top[k] for k in ("status","case_count","numerical_bitwise_checks","feedback_replay_configurations","wall_seconds")}),flush=True)
    return 0 if full else 1
if __name__=="__main__":raise SystemExit(main())
