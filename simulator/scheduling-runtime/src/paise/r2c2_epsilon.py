"""Bounded stop/freeze experiments using the unchanged real attention backend."""
import argparse,csv,json,math,time
from pathlib import Path
from .r2c2_feedback import EMAFeedback

def ideal_confirmation(bias,epsilon,smoothing=.8,window=8,hold=8):
    if epsilon<=0 or abs(bias)>=1 or not 0<smoothing<1:
        raise ValueError("invalid theory input")
    n=1 if abs(bias)==0 else max(1,math.ceil(math.log(abs(bias)/epsilon)/math.log(1/smoothing)-1e-12))
    return dict(first_update=n,confirmed_update=n+hold-1,observations=n+hold+window-2)

class StopState:
    """Past-only envelope has conditional stationarity coverage, not an IID CI."""
    def __init__(self,rule,epsilon,smoothing=.8,window=8,hold=8):
        if rule not in ("oracle","observed") or epsilon<=0:raise ValueError("invalid stop rule")
        self.rule=rule;self.epsilon=epsilon;self.window=window;self.hold=hold
        self.feedback=EMAFeedback(smoothing,window)
        self.means=[];self.streak=0;self.bound=None;self.interval=None;self.first_confirmation=None
    def observe(self,actual,predicted,target=None):
        eta=self.feedback.observe(actual,predicted)
        if self.feedback.updates==0:return
        self.means.append(sum(self.feedback.ratios)/self.window)
        if self.rule=="oracle":
            if target is None or target<=0:raise ValueError("oracle needs independent target")
            self.bound=abs(eta/target-1)
        else:
            if target is not None:raise ValueError("past-only rule must not receive target")
            if len(self.means)<self.window:self.streak=0;return
            low=min(self.means);high=max(self.means);span=high-low
            low-=2*span+1/predicted;high+=2*span+1/predicted
            self.interval=(low,high)
            self.bound=max(abs(eta/low-1),abs(eta/high-1)) if low>0 else math.inf
        self.streak=self.streak+1 if self.bound<=self.epsilon else 0
        if self.streak>=self.hold and self.first_confirmation is None:
            self.first_confirmation=dict(update=self.feedback.updates,observation=self.feedback.observations)
    def ready(self):return self.streak>=self.hold

def run(argv):
    from .hardware import Hardware
    from .r2c2_closedloop import AttentionBlock,OPS
    from .r2c2_grid import sha,dump
    p=argparse.ArgumentParser()
    for n in ("root","input","output","reference"):p.add_argument("--"+n,required=True)
    p.add_argument("--policy",choices=("fixed","online","reference","two_stage_oracle","two_stage_observed"),required=True)
    for n in ("batch","context","seed"):p.add_argument("--"+n,type=int,required=True)
    p.add_argument("--capacity",type=int,default=1024)
    p.add_argument("--samples",type=int,default=32)
    p.add_argument("--epsilon",type=float,default=.01)
    p.add_argument("--bias",type=float,default=.2)
    p.add_argument("--max-calibration",type=int,default=64)
    p.add_argument("--growth",action="store_true")
    a=p.parse_args(argv);root=Path(a.root);out=Path(a.output)
    if a.bias<=-1 or not 0<a.epsilon<1 or a.samples<1 or a.max_calibration<15:raise ValueError("invalid parameters")
    if a.context+(a.samples-1 if a.growth else 0)>a.capacity:raise ValueError("context exceeds capacity")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"observations.csv").exists():raise ValueError("never overwrite evidence")
    start_wall=time.monotonic();hw=Hardware(root/"configs/hardware/gpu_trace_512.json")
    cal=json.loads(Path(a.reference).read_text())
    if cal["status"]!="passed" or (cal["batch"],cal["context"],cal["capacity"])!=(a.batch,a.context,a.capacity):
        raise ValueError("unqualified reference")
    if cal["hardware_sha256"]!=sha(hw.path):raise ValueError("reference hardware mismatch")
    block=AttentionBlock(root,Path(a.input),hw,a.batch,a.context,a.capacity)
    post_init=block.backend.now();startup_other=post_init-block.init_ticks
    p0={op:(1+a.bias)*block.prediction_base(op,a.context,cal) for op in OPS}
    target={op:cal["means_ticks"][op]/p0[op] for op in OPS}
    eta={op:(target[op] if a.policy=="reference" else 1.) for op in OPS}
    rule="observed" if a.policy=="two_stage_observed" else "oracle"
    stops={op:StopState(rule,a.epsilon) for op in OPS}
    online={op:EMAFeedback(.8,8) for op in OPS}
    theory=ideal_confirmation(a.bias,a.epsilon)
    dump(out/"theory-before-sampling.json",dict(registered_before_warmup=True,
         assumptions="constant mean, noiseless full PIM feedback, EMA .8/window8/hold8",
         oracle_prediction=theory,context=a.context,bias=a.bias,epsilon=a.epsilon,
         observed_rule="past window means min/max expanded by twice their range and one tick; 8 window means minimum",
         observed_assumption="stationary target ratio lies within envelope; no IID or distribution-free guarantee",
         unknown_target_not_passed_to_observed_rule=True))
    for i in range(8):block.step(-8+i,a.context,{op:"pim" for op in OPS})
    post_warmup=block.backend.now();warmup_ticks=post_warmup-post_init
    steps=[];observations=[];counts={op:{} for op in OPS};feedback_calls=0
    fields=["phase","stage_step","operator","resource","context","actual_ticks","gpu_cost_ticks",
            "prediction_base","eta_before","eta_after","relative_reference_error","bound","streak","updates","observations"]
    with (out/"observations.csv").open("w",newline="") as of,(out/"steps.csv").open("w",newline="") as sf,(out/"events.jsonl").open("w") as ef:
        ow=csv.DictWriter(of,fieldnames=fields);ow.writeheader();sw=None
        def execute(phase,index,s,resources,update):
            nonlocal feedback_calls,sw
            before_eta=dict(eta)
            rr,step=block.step(index,s,resources)
            if update=="online":
                for row in rr:
                    op=row["operator"]
                    if row["resource"]=="pim":
                        prediction=(1+a.bias)*block.prediction_base(op,s,cal)
                        eta[op]=online[op].observe(row["actual_ticks"],prediction);feedback_calls+=1
            elif update=="stop":
                for row in rr:
                    op=row["operator"]
                    stops[op].observe(row["actual_ticks"],p0[op],target[op] if rule=="oracle" else None)
                    eta[op]=stops[op].feedback.eta;feedback_calls+=1
            for row in rr:
                op=row["operator"]
                state=stops[op] if update=="stop" else None
                fb=state.feedback if state else online[op] if update=="online" else None
                record=dict(phase=phase,stage_step=index,operator=op,resource=row["resource"],context=s,
                    actual_ticks=row["actual_ticks"],gpu_cost_ticks=row["gpu_cost_ticks"],
                    prediction_base=(1+a.bias)*block.prediction_base(op,s,cal),
                    eta_before=before_eta[op],eta_after=eta[op],
                    relative_reference_error=eta[op]/target[op]-1,
                    bound=state.bound if state else None,streak=state.streak if state else None,
                    updates=fb.updates if fb else None,observations=fb.observations if fb else None)
                ow.writerow(record);observations.append(record)
                if phase=="evaluation":
                    counts[op][row["resource"]]=counts[op].get(row["resource"],0)+1
            step.update(phase=phase,stage_step=index);steps.append(step)
            if sw is None:sw=csv.DictWriter(sf,fieldnames=list(step));sw.writeheader()
            sw.writerow(step)
            for e in block.stats.events:ef.write(json.dumps(dict(e,experiment_phase=phase,stage_step=index))+"\n")
            if index%8==0:
                of.flush();sf.flush();ef.flush()
                dump(out/"progress.json",dict(phase=phase,completed=index,planned=a.samples,wall_seconds=time.monotonic()-start_wall))
                print("EPS_PROGRESS",a.policy,phase,index,round(time.monotonic()-start_wall,1),flush=True)
        calibrated=True;cal_observations=0;cal_start=block.backend.now()
        if a.policy.startswith("two_stage"):
            calibrated=False
            for i in range(1,a.max_calibration+1):
                execute("calibration",i,a.context,{op:"pim" for op in OPS},"stop")
                cal_observations=i
                if all(stops[op].ready() for op in OPS):
                    calibrated=True;break
        cal_ticks=block.backend.now()-cal_start
        frozen=dict(eta);eval_start=block.backend.now()
        if calibrated:
            for i in range(1,a.samples+1):
                s=a.context+i-1 if a.growth else a.context
                prediction={op:(1+a.bias)*block.prediction_base(op,s,cal) for op in OPS}
                resources={op:("pim" if eta[op]*prediction[op]<block.gpu_cost(op,s).upper_ticks else "gpu") for op in OPS}
                execute("evaluation",i,s,resources,"online" if a.policy=="online" else None)
                if a.policy.startswith("two_stage") and eta!=frozen:raise ValueError("frozen coefficients changed")
        eval_ticks=block.backend.now()-eval_start;total=block.backend.now()
        exclusive=startup_other+block.init_ticks+warmup_ticks+cal_ticks+eval_ticks
        if total!=exclusive or cal_ticks+eval_ticks!=sum(x["total_ticks"] for x in steps):
            raise ValueError("exclusive time sum mismatch")
    confirmation={op:dict(first_confirmation=stops[op].first_confirmation,updates=stops[op].feedback.updates,
        observations=stops[op].feedback.observations,bound=stops[op].bound,interval=stops[op].interval,
        relative_reference_error=frozen[op]/target[op]-1) for op in OPS} if a.policy.startswith("two_stage") else {}
    report=dict(status="passed" if calibrated else "calibration_budget_exhausted",policy=a.policy,batch=a.batch,
        context=a.context,capacity=a.capacity,seed=a.seed,samples=a.samples,growth=a.growth,bias=a.bias,epsilon=a.epsilon,
        tick_hz=hw.tick_hz,initialization_ticks=block.init_ticks,startup_other_ticks=startup_other,warmup_ticks=warmup_ticks,
        calibration_ticks=cal_ticks,evaluation_ticks=eval_ticks,total_ticks=total,exclusive_sum_ticks=exclusive,
        calibration_observations=cal_observations,max_calibration_observations=a.max_calibration,
        frozen_eta=frozen,confirmation=confirmation,resources=counts,checks=dict(block.checks),
        feedback_observe_calls=feedback_calls,feedback_hardware_ticks_included=False,
        hardware_sha256=sha(hw.path),input_sha256=sha(a.input),reference_sha256=sha(a.reference),
        source_scope="pretrained GPT2 layer0 attention fragment; not full-model generation",
        gpu_timing="unchanged architectural512GB/s model",actual_PIM_executed=True,
        reference_acquisition_in_total=False,calibration_full_fragments_charged_once=True,
        original_online_feedback_during_normal_work_not_charged_as_extra=True,
        wall_seconds=time.monotonic()-start_wall,oracle_theory=theory,
        observed_rule_uses_independent_reference=False if rule=="observed" else None)
    block.backend.dump_stats();dump(out/"result.json",report)
    print("EPS_FINISHED",a.policy,report["status"],cal_observations,cal_ticks,eval_ticks,flush=True)
