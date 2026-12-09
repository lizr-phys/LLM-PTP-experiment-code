"""Replay whole-layer policies causally, and drive the same policy in gem5."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
from time import thread_time_ns
from types import SimpleNamespace

ROOT = Path("/home/lizr/projects/PAISE")
sys.path.insert(0,str(ROOT/"src"))
from paise.hardware import Hardware
from paise.layout import Layout, ColumnSequentialLayout
from paise.model import SPECS
from paise.r2c2_decision_stop import DecisionStopController
from paise.r2c2_feedback import EMAFeedback
from paise.scheduler import StaticScheduler

OPS = {"AS":"attention_scores","AV":"attention_values"}
ARMS = ("paise","paper_ema","w8","static_prior","ema_prior","force_once",
        "gate","gate_shared","oracle")
COMPONENTS = ("dla","pim_compute","transfer","sync","gpu_compute","kv_update")
SQRT2 = math.sqrt(2.)


def gpu_ticks(hw, batch, spec, context, op):
    heads = batch*spec.heads
    width = spec.head_dim
    vec = heads*context*width
    if op=="AS":
        return hw.cost(2*(vec+heads*width),2*heads*context,3*vec,
                       math.ceil(heads*context/4)).upper_ticks
    return hw.cost(2*(vec+heads*context),2*heads*width,3*vec,
                   math.ceil(heads*width/4)).upper_ticks


def rows_at(path):
    with path.open(newline="") as stream:
        return [{key:value if key in ("operator","device") else int(value)
                 for key,value in row.items()} for row in csv.DictReader(stream)]


def calibrated(rows, layers, growth, base_context, uncertainty=.08):
    """Independent shape prior. Uniform three-point model uncertainty."""
    buckets = {(layer,op):[] for layer in range(layers) for op in OPS}
    for row in rows:
        if row["device"]!="pim":
            raise ValueError("Calibration must time the actual PIM path")
        if not growth or row["context"]==base_context:
            buckets[row["layer"],row["operator"]].append(row["actual_ticks"]/row["gpu_ticks"])
    bounds = {}
    for key, values in buckets.items():
        mu = median(values)
        jitter = median(abs(value-mu) for value in values)
        sigma = max(mu*.003,1.4826*jitter)
        bounds[key] = ((mu*(1-uncertainty),mu,mu*(1+uncertainty)),sigma)
    return bounds


def posterior(values, sigma, y):
    logs = [-.5*((x-y)/sigma)**2 for x in values]
    maximum = max(logs)
    weights = [math.exp(value-maximum) for value in logs]
    return sum(x*w for x,w in zip(values,weights))/sum(weights)


@lru_cache(maxsize=65536)
def one_sample_value(values, sigma):
    """Value and infinite-precision limit in units of the current GPU duration."""
    mu = mean(values)
    if min(values)>=1. or max(values)<=1.:
        return 0.,0.
    perfect = min(1.,mu)-mean(min(1.,x) for x in values)
    lo,hi=min(values)-12*sigma,max(values)+12*sigma
    # Posterior mean is monotone for a discrete prior with common Gaussian noise.
    for _ in range(34):
        mid=(lo+hi)/2
        if posterior(values,sigma,mid)<1.:
            lo=mid
        else:
            hi=mid
    cut=(lo+hi)/2
    if mu>=1.:
        value=mean((1.-x)*.5*math.erfc((x-cut)/(SQRT2*sigma)) for x in values)
    else:
        value=mean((x-1.)*.5*math.erfc((cut-x)/(SQRT2*sigma)) for x in values)
    if value < -1e-9 or value > perfect+1e-9:
        raise ValueError(f"Invalid value of sample {value=} {perfect=}")
    return max(0., min(value,perfect)),perfect


class Policy:
    def __init__(self, arm, hw, spec, batch, ctx, cap, timegrid, priors, bias, probe_control_ns):
        self.arm = arm
        self.priors = priors
        self.timegrid = timegrid
        self.suffix = {op:[sum(grid[index+1:]) for index in range(len(grid))]
                       for op,grid in timegrid.items()}
        self.prediction = {key: mean(values) for key,(values,_) in priors.items()}
        self.biased = {key: ratio*(1+bias) for key,ratio in self.prediction.items()}
        self.estimate = (self.biased if arm=="gate_shared" else self.prediction).copy()
        self.gate_values = {}
        if arm in ("gate","gate_shared"):
            self.gate_values = {
                key:(tuple(x*(1+bias) for x in values),sigma) if arm=="gate_shared" else (values,sigma)
                for key,(values,sigma) in priors.items()}
        self.pending = set()
        self.observed = set()
        self.sampling = {}
        self.counters = Counter()
        self.static = {}
        if arm=="paise":
            # Matching the original comparison: fixed static placement; a common
            # resident mirror has already paid for load and layout construction.
            shape=SimpleNamespace(max_sequence=ctx+len(timegrid["AS"]),layers=spec.layers,heads=spec.heads)
            resident=SimpleNamespace(pack_cost=lambda *_:SimpleNamespace(upper_ticks=0))
            static=StaticScheduler(shape,resident,ctx,batch)
            m=batch*spec.heads
            c=hw.pim["channels"]
            layouts={"AS":Layout(m,cap,spec.head_dim,c,4),
                     "AV":ColumnSequentialLayout(m,spec.head_dim,cap,c,1)}
            for key, ratio in self.biased.items():
                _,op=key
                g=timegrid[op][0]
                item=static.decide(OPS[op],layouts[op],g,g*ratio,0,0,0)
                self.static[key]=item.resource
                if item.resource!=("pim" if ratio<1. else "gpu"):
                    raise ValueError("PAISE resident incentive mismatch")
        self.ema = {key:EMAFeedback(.8,8) for key in priors} if arm in ("paper_ema","ema_prior") else {}
        self.w8 = []
        if arm=="w8":
            gpu={op:timegrid[op][0] for op in OPS}
            self.w8 = [DecisionStopController(
                {op:gpu[op]*self.biased[layer,op] for op in OPS},gpu)
                for layer in range(spec.layers)]
        self.control_ticks=probe_control_ns*hw.tick_hz/1e9

    def choose(self,layer,op,step,gpu):
        key=(layer,op)
        if gpu!=self.timegrid[op][step]:
            raise ValueError("GPU cost plan did not match the current workload")
        arm=self.arm
        if arm=="paise":
            return self.static[key],False
        if arm=="w8":
            return self.w8[layer].choose()[op],False
        if arm in ("paper_ema","ema_prior"):
            prior=self.biased if arm=="paper_ema" else self.prediction
            ratio=prior[key]*self.ema[key].eta
        else:
            ratio=self.estimate[key]
        default="pim" if ratio<1. else "gpu"
        if key in self.observed or arm not in ("gate","gate_shared","force_once"):
            return default,False
        if arm=="force_once":
            self.pending.add(key)
            self.sampling[key]=dict(first_step=step,default=default)
            return "pim", default=="gpu"
        values,sigma=self.gate_values[key]
        evsi, evpi = one_sample_value(values,sigma)
        immediate = max(0.,ratio-1.)*gpu
        cost = immediate+self.control_ticks
        benefit = self.suffix[op][step]*evsi
        if key not in self.sampling:
            self.sampling[key]=dict(first_step=step,default=default,evsi_ratio=evsi,
                                    evpi_ratio=evpi,expected_cost_ticks=cost,
                                    expected_benefit_ticks=benefit,
                                    predicted_net_ticks=benefit-cost)
        if evsi>0. and benefit>cost:
            self.sampling[key]["sample_step"]=step
            self.pending.add(key)
            return "pim", default=="gpu"
        return default,False

    def observe(self,layer,op,step,route,elapsed,gpu):
        if route!="pim":
            return
        key=(layer,op)
        arm=self.arm
        if arm in ("paper_ema","ema_prior"):
            base=self.biased if arm=="paper_ema" else self.prediction
            self.ema[key].observe(elapsed,base[key]*gpu)
        elif arm=="w8":
            self.w8[layer].observe(op,route,elapsed,step+1)
        elif key in self.pending:
            if arm=="force_once":
                values,sigma=self.priors[key]
            else:
                values,sigma=self.gate_values[key]
            self.estimate[key]=posterior(values,sigma,elapsed/gpu)
            self.observed.add(key)
            self.pending.remove(key)
            self.counters["posterior_updates"]+=1
            self.sampling[key].update(sample_ticks=elapsed,posterior_ratio=self.estimate[key])

    def summary(self):
        return {
            "posterior_updates":self.counters["posterior_updates"],
            "ema_updates":sum(x.updates for x in self.ema.values()),
            "w8_updates":sum(state.feedback.updates for w in self.w8 for state in w.states.values()),
            "samples":[dict(layer=layer,operator=op,**item) for (layer,op),item in self.sampling.items()]}


def get_setup(hw, args, cal, horizon, penalties=None):
    spec = SPECS[args.model]
    deltas=dict.fromkeys(OPS,0) if penalties is None else penalties
    timegrid={op:[gpu_ticks(hw,args.batch,spec,args.context+(i if args.growth else 0),op)+deltas[op]
                  for i in range(horizon)] for op in OPS}
    priors = calibrated(cal,spec.layers,args.growth,args.context)
    # Express training measurements relative to the emulated GPU cost. The
    # absolute PIM training prediction is unchanged by added GPU contention.
    for key,(values,sigma) in priors.items():
        op=key[1]
        scale=gpu_ticks(hw,args.batch,spec,args.context,op)/timegrid[op][0]
        priors[key]=(tuple(value*scale for value in values),sigma*scale)
    return spec,timegrid,priors


def live_policy(args, block):
    hw=block.hw
    cal=rows_at(args.calibration)
    spec, grid, priors = get_setup(hw,args,cal,args.steps,getattr(args,"gpu_penalties",None))
    started=thread_time_ns()
    controller=Policy(args.arm,hw,spec,args.batch,args.context,args.capacity,grid,
                      priors,args.bias,50)
    setup_ns=thread_time_ns()-started
    def choose(layer,op,step,context,gpu):
        start=thread_time_ns()
        device,probe=controller.choose(layer,op,step,gpu)
        return device,thread_time_ns()-start,probe
    def observe(layer,op,route,elapsed,gpu):
        start=thread_time_ns()
        controller.observe(layer,op,block.executor.token,route,elapsed,gpu)
        return thread_time_ns()-start
    return choose,observe,lambda: {"control_setup_ns":setup_ns,**controller.summary()}


def replay(hw, args, actual, cal, horizon, arm, bias, penalties):
    spec,grid,priors=get_setup(hw,args,cal,horizon,penalties)
    one_sample_value.cache_clear()
    start=thread_time_ns()
    controller=(None if arm=="oracle" else
                Policy(arm,hw,spec,args.batch,args.context,args.capacity,grid,priors,bias,50))
    control_ns=thread_time_ns()-start if controller else 0
    counts=Counter()
    decisions=[]
    total=0
    for row in actual:
        step,layer,op=row["step"],row["layer"],row["operator"]
        if step>=horizon:
            continue
        pp=row["actual_ticks"]
        gg=grid[op][step]
        if row["gpu_ticks"]+penalties[op]!=gg or row["device"]!="pim":
            raise ValueError("Measured costs and analytical GPU path do not align")
        if controller is None:
            device,probe=("pim" if pp<gg else "gpu"),False
            spent=0
        else:
            start=thread_time_ns()
            device,probe=controller.choose(layer,op,step,gg)
            spent=thread_time_ns()-start
        duration=pp if device=="pim" else gg
        if controller:
            start=thread_time_ns()
            controller.observe(layer,op,step,device,duration,gg)
            spent+=thread_time_ns()-start
        control_ns+=spent
        parts=({comp:row[comp] for comp in COMPONENTS} if device=="pim"
               else {comp:(row["gpu_ticks"] if comp=="gpu_compute" else
                           penalties[op] if comp=="sync" else 0) for comp in COMPONENTS})
        counts.update(parts)
        counts["resident_kv"]+=sum(row["kv_"+comp] for comp in COMPONENTS)
        counts["scale_softmax"]+=row["softmax_ticks"]
        counts["wrong"]+=duration>min(pp,gg)
        counts["oracle_gap"]+=duration-min(pp,gg)
        counts["forced_probes"]+=probe
        counts[op+"_pim"]+=device=="pim"
        total+=duration+row["common_ticks"]
        decisions.append(dict(step=step,layer=layer,operator=op,device=device,probe=int(probe),
                              gpu_ticks=gg,pim_reference_ticks=pp,used_ticks=duration,
                              oracle_gap_ticks=duration-min(pp,gg),control_ns=spent,**parts))
    if len(decisions)!=2*spec.layers*horizon or sum(
        counts[x] for x in (*COMPONENTS,"resident_kv","scale_softmax"))!=total:
        raise ValueError("Replay accounting failed")
    if horizon>1 and min(row["step"] for row in actual)!=0:
        raise ValueError("Missing first validation step")
    return dict(total_ticks=total,control_ns=control_ns,
                **counts,**(controller.summary() if controller else {})),decisions


def save_csv(path, records):
    fields=list(dict.fromkeys(key for row in records for key in row))
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def penalty_targets(args, cal, target, op):
    center=median(row["actual_ticks"] for row in cal if row["operator"]==op and row["step"]==0)
    gg=next(row["gpu_ticks"] for row in cal if row["operator"]==op)
    extra=max(0,round((center/target-gg)/1000)*1000)
    return dict.fromkeys(OPS,0) | {op:extra}


def evaluate(folder, dest):
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    validation=json.loads((folder/"validation.json").read_text())
    training=json.loads((folder/"calibration.json").read_text())
    args=SimpleNamespace(**validation)
    train=(folder/"calibration.csv")
    cal,actual=rows_at(train),rows_at(folder/"validation.csv")
    assert validation["input_sha256"]!=training["input_sha256"]
    assert len(cal)==training["steps"]*training["layers"]*2
    assert sum(row["actual_ticks"]+row["common_ticks"] for row in actual)==args.device_ticks
    assert args.tick_hz==hw.tick_hz
    zero=dict.fromkeys(OPS,0)
    stress=[("native",b,zero) for b in (-.99,0.,.8)]
    if args.steps>=16:
        for op in OPS:
            for name,t,bias in (("can_repay",.97,.08),("PIM_slower",1.02,.05)):
                penalties=penalty_targets(args,cal,t,op)
                if penalties[op]:
                    stress.append((f"{op}_{name}",bias,penalties))
    results=[]
    layers=[]
    sample_log=[]
    for scenario,bias,penalties in stress:
        horizons=(4,16,32) if args.steps>=32 else tuple(sorted({min(4,args.steps),args.steps}))
        for horizon in horizons:
            reference,_=replay(hw,args,actual,cal,horizon,"oracle",bias,penalties)
            best=reference["total_ticks"]
            baseline=None
            for arm in ARMS:
                report, decisions=replay(hw,args,actual,cal,horizon,arm,bias,penalties)
                ticks=report["total_ticks"]
                if arm=="paise":
                    baseline=ticks
                assert ticks>=best
                identity=dict(workload=folder.name,scenario=scenario,bias=bias,policy=arm,
                              model=args.model,layers=args.layers,batch=args.batch,
                              context=args.context,capacity=args.capacity,steps=horizon,growth=args.growth)
                scale=1000/hw.tick_hz
                init=sum(args.initialization.values())
                calib=sum(training["initialization"].values())+training["device_ticks"]+training["warmup_ticks"]
                samples=report.pop("samples",[])
                results.append(dict(**identity,**report,device_ms=ticks*scale,reference_ms=best*scale,
                                    vs_paise=baseline/ticks,paise_potential=baseline/best,
                                    share_of_oracle_savings=((baseline-ticks)/(baseline-best) if baseline>best else ""),
                                    initialization_ms=init*scale,warmup_ms=args.warmup_ticks*scale,
                                    calibration_ms=calib*scale,
                                    attention_cold_ms=(ticks+init)*scale,
                                    serial_device_plus_host_ms=ticks*scale+report["control_ns"]/1e6,
                                    extra_as_ticks=penalties["AS"],extra_av_ticks=penalties["AV"]))
                for sample in samples:
                    sample_log.append(dict(**identity,**sample))
                if horizon==args.steps or horizon==32:
                    by_layer=Counter()
                    for row in decisions:
                        layer,op=row["layer"],row["operator"]
                        for key in ("used_ticks","oracle_gap_ticks","probe","control_ns"):
                            by_layer[layer,op,key]+=row[key]
                        by_layer[layer,op,"pim_count"]+=row["device"]=="pim"
                    for layer in range(spec_layers:=args.layers):
                        for op in OPS:
                            layers.append(dict(**identity,layer=layer,operator=op,
                                               **{key:by_layer[layer,op,key] for key in (
                                                   "used_ticks","oracle_gap_ticks","probe","control_ns","pim_count")}))
    dest.mkdir(parents=True,exist_ok=False)
    save_csv(dest/"summary.csv",results)
    save_csv(dest/"by-layer.csv",layers)
    save_csv(dest/"sample-decisions.csv",sample_log)
    print(folder.name,len(actual),"fresh paired PIM calls",len(results),"summary rows",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    evaluate(args.trace,args.output)
