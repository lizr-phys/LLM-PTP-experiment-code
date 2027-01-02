"""Evaluate a KV-capacity-aware admission policy using independently timed paths."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import thread_time_ns

ROOT = Path("/home/lizr/projects/PAISE")
sys.path.insert(0,str(ROOT / "src"))
from paise.feedback_rule_study import feedback_score
from paise.hardware import Hardware
from paise.layout import ColumnSequentialLayout, Layout
from paise.model import SPECS
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_warmstart import WarmStartFeedback
from paise.scheduler import StaticScheduler

HARDWARE = ROOT / "configs/hardware/gpu_trace_iccd_1000.json"
NAMES = {"AS":"attention_scores", "AV":"attention_values"}
LAYOUT = {"AS":Layout,"AV":ColumnSequentialLayout}
POLICIES = ("paise", "paper_ema", "w8", "fixed_capacity_oracle", "candidate")


@dataclass(frozen=True)
class Profile:
    capacity: int
    rows: int
    gpu: int
    pim: int
    core: int
    native: int
    mirror: int
    load: int
    setup: int

    def fit(self, context, tokens, growth):
        return min(tokens, max(0,self.capacity-context+1)) if growth else tokens

    def benefit(self, context, tokens, cold, guard, growth):
        use = self.fit(context,tokens,growth)
        return use*(self.gpu - (1+guard)*(self.pim+self.mirror)) - cold*self.setup


@dataclass(frozen=True)
class Allocation:
    profiles: tuple
    counts: tuple

    def used_rows(self):
        return sum(p.rows*n for p,n in zip(self.profiles,self.counts,strict=True))

    def resident_cost(self):
        return sum(p.setup*n for p,n in zip(self.profiles,self.counts,strict=True))


def read_profiles(folder):
    cases = defaultdict(dict)
    for path in sorted(folder.glob("*/summary.json")):
        status = json.loads(path.read_text())
        with path.with_name("native.csv").open(newline="") as source:
            records = list(csv.DictReader(source))
        sample_count = status["samples"]
        expected = [(str(t),op) for t in range(sample_count) for op in NAMES]
        if (status["status"] != "passed" or status["numerical_checks"] != 2*sample_count
                or [(r["step"],r["operator"]) for r in records] != expected):
            raise ValueError(f"Incomplete native sample {path}")
        key = (status["model"],status["batch"],status["context"])
        cap = status["capacity"]
        case = {"seed":status["seed"], "input_sha256":status["input_sha256"],
                "canonical_kv_ticks":round(median(int(r["canonical_kv_ticks"])
                                                 for r in records if r["operator"]=="AS"))}
        for op in NAMES:
            selected = [r for r in records if r["operator"]==op]
            for r in selected:
                if int(r["pim_ticks"]) != sum(int(r[c]) for c in
                         ("pim_compute","transfer","sync","fused_reduce","atu","dla")):
                    raise ValueError(f"Unclosed operator sample {path}")
            def value(field):
                return round(median(int(r[field]) for r in selected))
            initial = status["initialization"][op]
            native = value("pim_compute") + value("transfer") + value("sync")
            case[op] = Profile(cap,status["layout_rows"][NAMES[op]],value("gpu_ticks"),
                               value("pim_ticks"),value("pim_compute"),native,
                               value("kv_mirror_ticks"),initial.get("transfer",0),
                               sum(initial.values()))
        if cap in cases[key]:
            raise ValueError(f"Duplicate profile {key}, capacity {cap}")
        for other in cases[key].values():
            if other["input_sha256"]!=case["input_sha256"]:
                raise ValueError(f"Capacities did not use the same input: {key}")
            if any(other[op].gpu != case[op].gpu for op in NAMES):
                raise ValueError(f"Effective GPU work changed with capacity: {key}")
        cases[key][cap] = case
    return cases


def layout_for(op, spec, hw, batch, cap):
    dim = spec.head_dim
    dims = (cap,dim,4) if op == "AS" else (dim,cap,1)
    return LAYOUT[op](batch*spec.heads,dims[0],dims[1],hw.pim["channels"],dims[2])


def paise_reference(profiles, hw, spec, batch, context, cap):
    paper = StaticScheduler(spec,hw,context,batch)
    sources = batch*spec.hidden*(context-1)*2
    decisions = []
    for op in NAMES:
        p = profiles[op]
        layout = layout_for(op,spec,hw,batch,cap)
        if p.rows != layout.span_rows:
            raise ValueError("Profile bank footprint disagrees with baseline layout")
        decisions.append(paper.decide(NAMES[op],layout,p.gpu,p.native,p.load,sources,
                                      p.pim-p.native+p.mirror))
    allocated = paper.allocate(decisions)["plan"]
    counts = tuple(sum(allocated[layer][NAMES[op]]=="pim" for layer in allocated) for op in NAMES)
    return Allocation(tuple(profiles[op] for op in NAMES),counts), tuple(d.incentive_ticks for d in decisions)


def choose(tiers, context, tokens, layers, budget, cold, guard=0, growth=False):
    candidates = tuple(tuple(values[op] for values in tiers.values()) for op in NAMES)
    best_saving = 0.
    best = Allocation((candidates[0][0],candidates[1][0]),(0,0))
    for k in candidates[0]:
        sk = k.benefit(context,tokens,cold,guard,growth)
        max_k = min(layers,budget//k.rows) if sk > 0 else 0
        for v in candidates[1]:
            sv = v.benefit(context,tokens,cold,guard,growth)
            for nk in range(max_k+1):
                nv = min(layers,(budget-nk*k.rows)//v.rows) if sv > 0 else 0
                net = sk*nk + sv*nv
                if net > best_saving:
                    best = Allocation((k,v),(nk,nv))
                    best_saving = net
    return best


def gpu_common(hw, spec, batch, context, canonical):
    """GPU operators outside the selected attention paths, from the model graph."""
    h, i, v = spec.hidden, spec.intermediate, spec.vocab
    llama = spec.architecture=="llama"

    def element(name, width, rows=batch, **traffic):
        return hw.elementwise(name,rows*width,rows,width,**traffic).upper_ticks

    norm_bytes = (h*2 if llama else h*4)+batch*h*2
    norm = element("rms_norm" if llama else "norm_attention",h,read_bytes=norm_bytes)
    linear = sum(hw.linear(m,n,batch,with_bias=not llama).upper_ticks
                 for m,n in ((3*h,h),(h,h),(i,h),(h,i)))
    if llama:
        linear += hw.linear(i,h,batch).upper_ticks
    nonlinear = element("silu_gate" if llama else "gelu",i)
    rope = element("rope",2*h) if llama else 0
    soft = element("attention_scale",context,batch*spec.heads)+element("softmax",context,batch*spec.heads)
    common = 2*(norm+element("residual_attention",h))+linear+nonlinear+rope+canonical+soft
    tail = element("embedding",h)+norm+hw.linear(v,h,batch).upper_ticks+element("argmax",v)
    return common*spec.layers+tail


def run(hw, spec, batch, context, tokens, plan, policy, incentives, cold, actual, growth):
    default = next(iter(actual.values()))
    common = gpu_common(hw,spec,batch,context,default["canonical_kv_ticks"])*tokens
    resident = 0
    routed = 0
    dispatch = hw.cost(32,8,8,1,descriptor=False).upper_ticks
    feedback = hw.cost(80,24,20,1,descriptor=False).upper_ticks
    host_started = thread_time_ns()
    for roles, old, n, score in zip(NAMES,plan.profiles,plan.counts,incentives,strict=True):
        p = actual[old.capacity][roles]
        if n > spec.layers:
            raise ValueError("Plan exceeds layer count")
        routed += tokens * (spec.layers-n)*p.gpu
        resident += cold*n*p.setup
        if n == 0:
            continue
        if policy in ("paper_ema","w8"):
            # Identical resident layer profiles let one state represent n identical copies.
            state = EMAFeedback(.8,8) if policy == "paper_ema" else WarmStartFeedback(.8,8)
            elapsed = 0
            fit = p.fit(context,tokens,growth)
            for step in range(tokens):
                if step>=fit:
                    elapsed += p.gpu
                    continue
                eta = state.eta
                ahead = old.pim+old.mirror
                use_pim = feedback_score("algorithm1_subtract",score,ahead,old.gpu,eta)>0
                elapsed += p.mirror + dispatch
                if use_pim:
                    elapsed += p.pim + feedback
                    if policy == "paper_ema" or state.observations < 8:
                        state.observe(p.pim+p.mirror,ahead)
                else:
                    elapsed += p.gpu
            routed += n*elapsed
        else:
            fit = p.fit(context,tokens,growth)
            routed += n*(fit*(p.pim+p.mirror)+(tokens-fit)*p.gpu)
    host_ns = thread_time_ns()-host_started
    return dict(common_ticks=common,attention_path_ticks=routed,admission_ticks=resident,
                projected_total_ticks=common+routed+resident,estimated_resident_rows=plan.used_rows(),
                as_cap=plan.profiles[0].capacity if plan.counts[0] else 0,
                av_cap=plan.profiles[1].capacity if plan.counts[1] else 0,
                as_layers=plan.counts[0],av_layers=plan.counts[1],
                as_pim_steps=plan.profiles[0].fit(context,tokens,growth) if plan.counts[0] else 0,
                av_pim_steps=plan.profiles[1].fit(context,tokens,growth) if plan.counts[1] else 0,
                offline_python_evaluation_ns=host_ns)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,nargs="+",required=True)
    parser.add_argument("--test",type=Path,nargs="+")
    parser.add_argument("--tokens",type=int,nargs="+",default=(10,32,64,128,256))
    parser.add_argument("--growth",action="store_true",help="Stop PIM routing at capacity. Times still use fixed-C samples.")
    parser.add_argument("--whole-horizon",action="store_true",help="Ablate use of a compact PIM prefix.")
    parser.add_argument("--guard",type=float,default=.02)
    parser.add_argument("--output",type=Path,required=True)
    opts=parser.parse_args()
    if min(opts.tokens)<1 or opts.guard<0:
        raise ValueError("Need positive output count and nonnegative guard")
    hw=Hardware(HARDWARE)
    # The profile measures native setup traffic with architectural packing.
    # Keep the baseline pack estimate in the same cost model.
    hw.dla_model=None
    estimated = {}
    held = {}
    for path in opts.train:
        estimated.update(read_profiles(path))
    if opts.test:
        for path in opts.test:
            held.update(read_profiles(path))
    rows=[]
    for (model,batch,context),train in sorted(estimated.items()):
        actual=held.get((model,batch,context),{}) if opts.test else train
        common_caps=sorted(train.keys() & actual.keys())
        if len(common_caps) < 2:
            continue
        if opts.test and any(train[c]["input_sha256"]==actual[c]["input_sha256"] or
                             train[c]["seed"]==actual[c]["seed"] for c in common_caps):
            raise ValueError("Holdout repeated training inputs")
        spec=SPECS[model]
        wide=max(common_caps)
        base,score=paise_reference(train[wide],hw,spec,batch,context,wide)
        for tokens in opts.tokens:
            if opts.growth and context+tokens-1>spec.max_sequence:
                continue
            required = context+tokens-1 if opts.growth and opts.whole_horizon else context
            possible = {c:train[c] for c in common_caps if c>=required}
            if not possible:
                continue
            budget = hw.pim["data_rows"]
            for cold in (False,True):
                for p in POLICIES:
                    plan=base
                    begin=thread_time_ns()
                    if p=="fixed_capacity_oracle":
                        plan=choose({wide:actual[wide]},context,tokens,spec.layers,budget,cold,growth=opts.growth)
                    elif p=="candidate":
                        plan=choose(possible,context,tokens,spec.layers,budget,cold,guard=opts.guard,growth=opts.growth)
                    schedule_ns=thread_time_ns()-begin
                    result=run(hw,spec,batch,context,tokens,plan,p,score,cold,actual,opts.growth)
                    rows.append(dict(model=model,batch=batch,context=context,tokens=tokens,cold=int(cold),
                                     reference_capacity=wide,policy=p,holdout=int(opts.test is not None),
                                     mode="fixed_C_tail" if opts.growth and not opts.whole_horizon else
                                          "fixed_C_whole_horizon" if opts.growth else "fixed_C",
                                     planner_ns=schedule_ns,**result))
    if not rows:
        raise SystemExit("Need at least two qualified capacities of the same shape")
    opts.output.parent.mkdir(parents=True,exist_ok=True)
    with opts.output.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows. One-layer measured PIM with projected full-model GPU graph. "
          f"Holdout={bool(opts.test)}, growth feasibility={opts.growth}.")


if __name__=="__main__":
    main()
