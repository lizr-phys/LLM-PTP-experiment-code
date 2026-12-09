"""Paired initial-prediction-error experiment using fresh actual PIM samples."""
import argparse,csv,json,math,time
from pathlib import Path
import numpy as np
from .r2c2_grid import PreparedBlock,sha,dump
from .r2c2_feedback import EMAFeedback

BIASES=(-80,-50,-30,-20,-10,-5,0,5,10,20,30,50,80)
LAMBDAS=(.7,.8,.9)

def ideal_confirm(lam,bias,epsilon=.01,hold=8):
    error=abs(bias)/100
    first=1 if error<=epsilon else max(1,math.ceil(math.log(epsilon/error)/math.log(lam)))
    return first+hold-1

def summarize(rows,epsilon=.01,hold=8):
    eligible=[r for r in rows if int(r["update"])>0]
    errors=[abs(float(r["relative_error_signed"])) for r in eligible]
    hit=None;run=0
    for i,error in enumerate(errors):
        run=run+1 if error<=epsilon+1e-14 else 0
        if run>=hold:hit=i;break
    start=None if hit is None else hit-hold+1
    last=errors[-128:]
    return dict(first_in_bound_update=next((int(r["update"]) for r,e in zip(eligible,errors) if e<=epsilon+1e-14),None),
      first_window_update=None if start is None else int(eligible[start]["update"]),
      confirmed_update=None if hit is None else int(eligible[hit]["update"]),
      confirmed_observation=None if hit is None else int(eligible[hit]["observation"]),
      censored=hit is None,
      sustained_to_end=False if start is None else all(e<=epsilon+1e-14 for e in errors[start:]),
      later_exit_count=0 if hit is None else sum(e>epsilon+1e-14 for e in errors[hit+1:]),
      last128_pass_fraction=sum(e<=epsilon+1e-14 for e in last)/len(last),
      final_relative_error=errors[-1],eligible_updates=len(eligible),
      tail_relative_error_rms=math.sqrt(sum(e*e for e in last)/len(last)))

def run(argv):
    from .hardware import Hardware
    p=argparse.ArgumentParser()
    for name in ("root","input","output"):p.add_argument("--"+name,required=True)
    p.add_argument("--mode",choices=("calibration","paired","single"),required=True)
    p.add_argument("--calibration");p.add_argument("--samples",type=int,default=512)
    p.add_argument("--warmup",type=int,default=8);p.add_argument("--window",type=int,default=8)
    p.add_argument("--lambda-value",type=float,default=.8);p.add_argument("--bias-percent",type=int,default=80)
    a=p.parse_args(argv);root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/"timing.csv").exists():raise ValueError("Never overwrite raw evidence")
    if a.samples<8 or a.window!=8 or a.warmup!=8:raise ValueError("Protocol mismatch")
    hw=Hardware(root/"configs/hardware/gpu_trace_512.json")
    cal=None
    if a.mode!="calibration":
        cal=json.loads(Path(a.calibration).read_text())
        if (cal["mode"]!="calibration" or cal["status"]!="passed" or cal["input_sha256"]!=sha(a.input)
            or cal["hardware_sha256"]!=sha(hw.path) or cal["samples"]<1024):
            raise ValueError("Unqualified calibration")
    begin=time.monotonic();block=PreparedBlock(root,Path(a.input),hw,128)
    if cal and cal["batch"]!=block.b:raise ValueError("Mismatched batch")
    combos=[(l,b) for l in LAMBDAS for b in BIASES] if a.mode=="paired" else [(a.lambda_value,a.bias_percent)]
    feedback={};pred={};means={} if cal is None else cal["reference_means_ticks"]
    if cal:
        for op in ("AS","AV"):
            for l,b in combos:
                key=(op,l,b);pred[key]=means[op]*(1+b/100)
                feedback[key]=EMAFeedback(l,a.window,1.0)
    rawfields=["batch","operator","phase","step","observation","pim_service_ticks","kernel_ticks","operator_ticks","kv_update_ticks","numerical_bitwise_passed"]
    fields=["batch","operator","lambda_value","bias_percent","observation","update","pim_service_ticks",
      "reference_mean_ticks","predicted_ticks","eta","target_ratio","corrected_ticks",
      "relative_error_signed","absolute_eta_error","old_absolute_eta_in_bound"]
    totals={"AS":[],"AV":[]};chains={key:[] for key in feedback};checks=0
    with (out/"timing.csv").open("w",newline="") as raw,(out/"feedback.csv").open("w",newline="") as fb:
        rw=csv.DictWriter(raw,fieldnames=rawfields);rw.writeheader()
        fw=csv.DictWriter(fb,fieldnames=fields);fw.writeheader()
        for index in range(a.warmup+a.samples):
            phase="warmup" if index<a.warmup else ("reference" if a.mode=="calibration" else "sample")
            observation=index-a.warmup+1 if index>=a.warmup else 0
            for row in block.step(index,phase):
                checks+=1;op=row["operator"];t=row["pim_service_ticks"]
                rw.writerow(dict(batch=block.b,observation=observation,**row))
                if observation:
                    totals[op].append(t)
                    if cal:
                        for l,b in combos:
                            key=(op,l,b);eta=feedback[key].observe(t,pred[key]);q=means[op]/pred[key]
                            rr=dict(batch=block.b,operator=op,lambda_value=l,bias_percent=b,
                                observation=observation,update=feedback[key].updates,pim_service_ticks=t,
                                reference_mean_ticks=means[op],predicted_ticks=pred[key],eta=eta,
                                target_ratio=q,corrected_ticks=eta*pred[key],
                                relative_error_signed=eta*pred[key]/means[op]-1,
                                absolute_eta_error=abs(eta-q),old_absolute_eta_in_bound=abs(eta-q)<=.01)
                            fw.writerow(rr);chains[key].append(rr)
            if (index+1)%32==0 or index+1==a.warmup+a.samples:
                raw.flush();fb.flush()
                dump(out/"progress.json",dict(mode=a.mode,batch=block.b,completed_observations=max(0,observation),
                    planned_observations=a.samples,independent_bitwise_checks=checks,wall_seconds=time.monotonic()-begin))
                print("BIAS_PROGRESS",a.mode,block.b,observation,a.samples,round(time.monotonic()-begin,1),flush=True)
    report=dict(status="passed",mode=a.mode,batch=block.b,samples=a.samples,warmup=a.warmup,window=a.window,
        kv_capacity=128,context=128,tick_hz=hw.tick_hz,independent_bitwise_checks=checks,
        input_sha256=sha(a.input),hardware_sha256=sha(hw.path),timing_sha256=sha(out/"timing.csv"),
        feedback_sha256=sha(out/"feedback.csv"),host_feedback_cost_is_not_simulated=True,
        fixed_placement=True,actual_fresh_simulator_process=True,wall_seconds=time.monotonic()-begin,
        reference_mean_is_finite_estimate=True,
        natural_predictor=dict(status="unavailable_in_probe",
          reason="Existing scheduler PIM cost is an actual nonzero profile, not an independent analytic static latency predictor. Do not relabel it as natural prediction."),
        timing_cv_percent={op:100*float(np.std(v,ddof=1)/np.mean(v)) for op,v in totals.items()})
    if a.mode=="calibration":
        means={op:float(np.mean(v)) for op,v in totals.items()}
        blockmeans={op:[float(np.mean(x)) for x in np.array_split(v,4)] for op,v in totals.items()}
        spread={op:(max(v)-min(v))/means[op] for op,v in blockmeans.items()}
        report.update(reference_means_ticks=means,quarter_means_ticks=blockmeans,quarter_relative_spread=spread,
            calibration_precision_gate=.002)
        if any(v>.002 for v in spread.values()):
            report["status"]="calibration_precision_gate_failed"
    else:
        summary=[]
        for key,rows in chains.items():
            op,l,b=key
            summary.append(dict(batch=block.b,operator=op,lambda_value=l,bias_percent=b,
                theoretical_confirmed_update=ideal_confirm(l,b),**summarize(rows)))
        report.update(reference_means_ticks=means,calibration_sha256=sha(a.calibration),
            feedback_conditions=len(combos),operator_endpoints=len(summary),
            measurement="Paired conditions updated online from the same new actual PIM executions; not independent physical runs",
            epsilon_relative_time=.01,hold=8,summary=summary)
    block.backend.dump_stats()
    dump(out/"result.json",report)
    if report["status"]!="passed":raise ValueError(report["status"])
