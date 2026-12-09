"""Cost-accounted offline reference for fixed-horizon GPU/PIM schedules."""
from dataclasses import dataclass

import numpy as np

from admission import Allocation, NAMES, SPECS, gpu_common, paise_reference
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_warmstart import WarmStartFeedback
from paise.active_study import feedback_score


@dataclass(frozen=True)
class Workload:
    spec: object
    batch: int
    context: int
    steps: int
    gpu: dict
    shared: int

    @property
    def gpu_total(self):
        return self.shared+self.spec.layers*sum(sum(v) for v in self.gpu.values())


def build_workload(planner, hw, shape, steps, tape):
    model,batch,context=shape
    spec=SPECS[model]
    canonical=next(iter(tape.values()))["canonical_kv_ticks"]
    gpu_ops={"AS":planner.prefix.gpu_scores,"AV":planner.prefix.gpu_values}
    contexts=range(context,context+steps)
    shared=sum(gpu_common(hw,spec,batch,z,canonical) for z in contexts)
    gpu={op:tuple(cost(hw,spec,batch,z).upper_ticks for z in contexts)
         for op,cost in gpu_ops.items()}
    return Workload(spec,batch,context,steps,gpu,shared)


def original_plan(hw, work, prior):
    cap=max(prior)
    return paise_reference(prior[cap],hw,work.spec,work.batch,work.context,cap)


def manuscript_ticks(hw, work, tape, allocation, initial_scores, policy):
    """Run only completed PIM feedback and keep resident mirrors live."""
    if policy not in ("paise","manuscript-ema","eight-stop","same-info-ema"):
        raise ValueError(policy)
    cost=work.shared
    select_cost=hw.cost(32,8,8,1,descriptor=False).upper_ticks
    sample_cost=hw.cost(80,24,20,1,descriptor=False).upper_ticks
    for op,prev,count,score in zip(NAMES,allocation.profiles,allocation.counts,initial_scores,strict=True):
        gpu=work.gpu[op]
        if count==0:
            cost+=work.spec.layers*sum(gpu)
            continue
        actual=tape[prev.capacity][op]
        fit=actual.fit(work.context,work.steps,True)
        cost+=(work.spec.layers-count)*sum(gpu)+count*sum(gpu[fit:])
        per_layer=actual.setup
        forecast=prev.pim+prev.mirror
        state=WarmStartFeedback(.8,8) if policy=="eight-stop" else EMAFeedback(.8,8)
        for t in range(fit):
            per_layer+=actual.mirror
            if policy=="paise":
                per_layer+=actual.pim
                continue
            per_layer+=select_cost
            if feedback_score("algorithm1_subtract",score,forecast,prev.gpu,state.eta)>0:
                per_layer+=actual.pim+sample_cost
                if policy!="eight-stop" or state.observations<8:
                    state.observe(actual.pim+actual.mirror,forecast)
            else:
                per_layer+=gpu[t]
        cost+=count*per_layer
    return int(cost)


def matching_info_plan(planner, hw, work, prior):
    x,y,nx,ny=planner.select(hw,work.spec,work.batch,work.context,prior,work.steps,True,())
    profiles=(x.profile,y.profile)
    scores=tuple(p.gpu-p.pim-p.mirror for p in profiles)
    return Allocation(profiles,(nx,ny)),scores


def whole_saving(gpu,pim,mirror,setup,fit):
    """Resident GPU steps pay mirror maintenance before a later PIM task."""
    incremental=0
    best=0
    for gpu_ticks in gpu[:fit]:
        incremental+=gpu_ticks-min(gpu_ticks,pim)-mirror
        best=max(best,incremental-setup)
    return best


def prefix_saving(gpu,pim_and_tail,setup):
    return max(0,sum(max(0,g-p) for g,p in zip(gpu,pim_and_tail,strict=True))-setup)


def schedule_bound(options, layers, rows):
    """Maximize independent layer/op savings within one legal row footprint."""
    previous=np.full(rows+1,-(1<<59),dtype=np.int64)
    previous[0]=0
    for variants in options:
        for _ in range(layers):
            current=previous.copy()
            for used,gain in variants:
                if 0<used<=rows and gain>0:
                    updated=previous[:-used]+gain
                    np.maximum(current[used:],updated,out=current[used:])
            previous=current
    best=int(previous.max())
    used=int(np.argmax(previous))
    return best,used


def legal_optimum(planner, hw, work, tape):
    """Oracle with full disclosure of the evaluated receipt and a fixed physical menu."""
    all_options=[]
    for op in NAMES:
        options=[]
        gpu=work.gpu[op]
        for cap,point in tape.items():
            p=point[op]
            fit=p.fit(work.context,work.steps,True)
            whole=whole_saving(gpu,p.pim,p.mirror,p.setup,fit)
            split=tuple(p.pim+planner.tail_cost(hw,work.spec,work.batch,work.context+t,t+1,op)
                        for t in range(work.steps))
            prefix=prefix_saving(gpu,split,p.setup) if cap>=work.context else 0
            options.append((p.rows,max(whole,prefix)))
        all_options.append(options)
    saved,used=schedule_bound(all_options,work.spec.layers,hw.pim["data_rows"])
    total=work.gpu_total-saved
    if total<work.shared or used>hw.pim["data_rows"]:
        raise ValueError("The purported legal bound is outside its physical menu")
    return total,used

