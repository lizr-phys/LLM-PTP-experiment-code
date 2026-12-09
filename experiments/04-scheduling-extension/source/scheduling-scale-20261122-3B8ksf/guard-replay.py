"""Check a causal GPU fallback when a prepared immutable PIM prefix stalls."""
import argparse
from collections import Counter
import csv
import importlib.util
from pathlib import Path
import sys

from admission import HARDWARE, Hardware, NAMES, SPECS, gpu_common, read_profiles


def load_model():
    spec=importlib.util.spec_from_file_location("guard_dual_model",Path(__file__).with_name("choose-dual-prefix.py"))
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import available path estimates")
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


class Recovery:
    """Only completed normal work changes the cooldown or the probe's eligibility."""

    def __init__(self):
        self.until = -1
        self.last_loss = 0

    def choose(self, step, layer, expected_gain, layers, remaining, expected_wait):
        if step < self.until:
            return False
        if not self.last_loss:
            return True
        if layer!=0:
            return False
        # Sensitivity parameters. A probe uses the first actual task in a
        # token and is worthwhile only if predicted future savings repay it.
        exposed = min(remaining,4)*layers*expected_gain
        return .25*exposed > .75*self.last_loss + expected_wait

    def observe(self, step, gpu, elapsed):
        if elapsed>=gpu:
            self.last_loss=elapsed-gpu
            self.until=step+4
        else:
            self.last_loss=0


def wait_ticks(scenario, op, step, layer, length, nominal):
    expensive = nominal if op=="AV" else .8*nominal
    if scenario=="steady_pim_queue":
        return int(expensive) if length//4<=step<3*length//4 else 0
    if scenario=="severe_pim_queue":
        return int(2.5*expensive) if length//4<=step<3*length//4 else 0
    if scenario=="late_pim_queue":
        return int(expensive) if step>=length//2 else 0
    if scenario=="first_layer_spike":
        return int(expensive) if layer==0 and length//4<=step<3*length//4 else 0
    if scenario=="av_only_queue":
        return int(expensive) if op=="AV" and length//4<=step<3*length//4 else 0
    return 0


def trials(hw,module,key,tiers,length,scenario):
    model,batch,context=key
    spec=SPECS[model]
    p=module.select(hw,spec,batch,context,tiers,length,True,NAMES)
    control={op:Recovery() for op in NAMES}
    counts=Counter()
    same_prior=next(iter(tiers.values()))
    observation_extra=round(100*hw.tick_hz/1e9)
    a=set(p[0].active)
    v=set(p[1].active)
    for step in range(length):
        s=context+step
        canonical=same_prior["canonical_kv_ticks"]
        shared=gpu_common(hw,spec,batch,s,canonical)
        for method in ("gpu","static","guard","oracle"):
            counts[method]+=shared
        for op,offer,n,active in zip(NAMES,p[:2],p[2:],(a,v),strict=True):
            gfn=module.prefix.gpu_scores if op=="AS" else module.prefix.gpu_values
            g=gfn(hw,spec,batch,s).upper_ticks
            if not n or step not in active:
                for method in ("gpu","static","guard","oracle"):
                    counts[method]+=g*spec.layers
                continue
            prefix=offer.mode=="prefix"
            if prefix:
                value=(offer.profile.pim+module.tail_cost(hw,spec,batch,s,step+1,op))
            else:
                value=offer.profile.pim+offer.profile.mirror
            for layer in range(spec.layers):
                counts["gpu"]+=g
                if layer>=n:
                    for method in ("static","guard","oracle"):
                        counts[method]+=g
                    continue
                elapsed=value+wait_ticks(scenario,op,step,layer,length,offer.profile.core)
                counts["static"]+=elapsed
                counts["oracle"]+=min(elapsed,g)
                if not prefix:
                    # A whole operator still owns a mutable mirror. The new
                    # rule is only tested on the read-only prefix placements.
                    counts["guard"]+=elapsed
                    continue
                if control[op].choose(step,layer,g-value,n,length-step,observation_extra):
                    control[op].observe(step,g,elapsed)
                    counts["guard"]+=elapsed+observation_extra
                    counts["guard_first_failures"]+=elapsed>g
                else:
                    counts["guard"]+=g+observation_extra
                    counts["gpu_fallback_tasks"]+=1
    setup=sum(offer.profile.setup*n for offer,n in zip(p[:2],p[2:],strict=True))
    return dict(model=model,batch=batch,context=context,tokens=length,scenario=scenario,
                static_vs_gpu=counts["gpu"]/(counts["static"]+setup),
                guarded_vs_gpu=counts["gpu"]/(counts["guard"]+setup),
                value_of_guard=(counts["static"]+setup)/(counts["guard"]+setup),
                ideal_devices_vs_gpu=counts["gpu"]/(counts["oracle"]+setup),
                gpu_fallback_tasks=counts["gpu_fallback_tasks"],
                failed_real_samples=counts["guard_first_failures"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profiles",type=Path,nargs="+")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    hw=Hardware(HARDWARE)
    ctl=load_model()
    scenarios=("nominal","steady_pim_queue","severe_pim_queue","late_pim_queue","first_layer_spike","av_only_queue")
    rows=[]
    for folder in args.profiles:
        for key,tiers in read_profiles(folder).items():
            if key not in (("gpt2_small",16,480),("llama2_7b",8,1024)):
                continue
            for length in (32,100):
                rows.extend(trials(hw,ctl,key,tiers,length,case) for case in scenarios)
    with args.output.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} modeled PIM delay scenarios")


if __name__=="__main__":
    main()
