"""Protect the original EMA with an offline, conservative placement decision."""
from collections import defaultdict
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path("/home/lizr/projects/PAISE")
BASE = ROOT / "results/scheduling-live-20261120"
PAY = ROOT / "results/scheduling-payback-20261121"
RANGE = ROOT / "results/scheduling-range-20261121"
sys.path.insert(0, str(BASE))
from evaluate import Hardware, OPS, Policy, get_setup, rows_at, save_csv

PIM_PADDING = 0.20
HOST_RESERVE_NS = 50_000
SHARED_RESERVE_PER_STEP_NS = 1000
SHARED_RESERVE_FRACTION = 0.01
SIGNATURE = ("model", "batch", "context", "capacity", "layers", "growth", "tick_hz", "layout_rows")
PRESSURES = {"near_previous": (BASE,"isolated-near"), "distance7": (PAY,"distance7"),
             "distance25": (PAY,"distance25")}


@dataclass(frozen=True)
class Profile:
    signature: tuple
    hardware_hash: str
    pim_bounds: dict
    shared_upper_ns_per_step: float
    cost_ns: float


@dataclass(frozen=True)
class Plan:
    routes: dict | None
    reason: str
    operator_saving_floor_ns: float = 0.
    shared_reserve_ns: float = 0.
    host_reserve_ns: int = 0
    min_profile_reuses: int | None = None

    @property
    def net_floor_ns(self):
        return self.operator_saving_floor_ns-self.shared_reserve_ns-self.host_reserve_ns


def signature(info):
    return tuple(info.get(k) for k in SIGNATURE)


def load_profile(folder, hw):
    meta = json.loads((folder/"calibration.json").read_text())
    if meta["status"]!="passed" or meta["growth"] or meta["tick_hz"]!=hw.tick_hz:
        raise ValueError("Calibration does not describe a validated fixed layout")
    recorded_hardware = json.loads((folder/"run-config.json").read_text())["hardware"]
    if hw.data != recorded_hardware:
        raise ValueError("Calibration was produced for a different hardware configuration")
    rows = rows_at(folder/"calibration.csv")
    bounds = defaultdict(list)
    common = defaultdict(int)
    for row in rows:
        if row["context"]!=meta["context"] or row["device"]!="pim":
            raise ValueError("Malformed PIM calibration")
        bounds[row["layer"],row["operator"]].append(row["actual_ticks"])
        common[row["step"]] += row["common_ticks"]
    expected = {(layer,op) for layer in range(meta["layers"]) for op in OPS}
    if set(bounds)!=expected or any(len(times)!=meta["steps"] for times in bounds.values()):
        raise ValueError("PIM calibration is missing work")
    tick_ns = 1e9/hw.tick_hz
    total = meta["device_ticks"]+sum(meta["initialization"].values())+meta["warmup_ticks"]
    intervals = {k:(min(v)*(1-PIM_PADDING),max(v)*(1+PIM_PADDING)) for k,v in bounds.items()}
    return Profile(signature(meta),hashlib.sha256(hw.path.read_bytes()).hexdigest(),intervals,
                   max(common.values())*tick_ns,total*tick_ns), rows, meta


def plan(hw, meta, calibration, cal_rows, steps, bias, penalties, *, cached_dispatch=True):
    # A missing or incompatible profile reuses the same original EMA entry point.
    if not cached_dispatch:
        return Plan(None, "ema_without_cached_dispatch")
    if (calibration is None or signature(meta)!=calibration.signature or meta.get("growth")
            or calibration.hardware_hash!=hashlib.sha256(hw.path.read_bytes()).hexdigest()):
        return Plan(None, "ema_without_matched_profile")
    if not isinstance(steps,int) or steps<1:
        return Plan(None, "ema_unknown_horizon")
    spec,grid,priors = get_setup(hw,SimpleNamespace(**meta),cal_rows,steps,penalties)
    original = Policy("paper_ema",hw,spec,meta["batch"],meta["context"],meta["capacity"],grid,priors,bias,50)
    faster = {}
    minimum = 0.
    for (layer, op), (low, high) in calibration.pim_bounds.items():
        g = grid[op][0]
        if high < g:
            winner,margin = "pim", g-high
        elif low > g:
            winner,margin = "gpu", low-g
        else:
            return Plan(None,"ema_overlapping_cost_envelopes")
        faster[layer,op] = winner
        initial,_ = original.choose(layer,op,0,g)
        if winner!=initial:
            window = original.ema[layer,op].ratios.maxlen
            proven_wrong_steps = steps if initial=="gpu" else min(steps,window)
            minimum += proven_wrong_steps*margin
    minimum *= 1e9/hw.tick_hz
    state = steps*max(SHARED_RESERVE_PER_STEP_NS,SHARED_RESERVE_FRACTION*calibration.shared_upper_ns_per_step)
    if minimum<=state+HOST_RESERVE_NS:
        return Plan(None,"ema_insufficient_saving",minimum,state)
    residual = minimum-state-HOST_RESERVE_NS
    reuses = int(calibration.cost_ns//residual)+1
    return Plan(faster,"fixed_placement",minimum,state,HOST_RESERVE_NS,reuses)


def total_ticks(rows):
    return sum(r["actual_ticks"]+r["common_ticks"] for r in rows)


def valid_envelope(profile, rows):
    return sum(1 for r in rows if r["device"]=="pim" and not
               (profile.pim_bounds[r["layer"],r["operator"]][0]
                <= r["actual_ticks"] <= profile.pim_bounds[r["layer"],r["operator"]][1]))


def summarize(row, decision, host_charged_ns):
    return row | dict(decision=decision.reason,operator_saving_floor_ns=decision.operator_saving_floor_ns,
                      shared_reserve_ns=decision.shared_reserve_ns,host_reserved_ns=host_charged_ns,
                      estimated_saved_floor_ns=decision.net_floor_ns,
                      min_reuses_if_new_calibration=decision.min_profile_reuses)


def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def native(hw):
    sweep = load_csv(RANGE/"initial-estimate-sweep.csv")
    assert len(sweep)==266
    parts = {}
    for r in sweep:
        name=r["workload"]
        if name in parts:
            continue
        folder=BASE/name
        profile,cal,train=load_profile(folder,hw)
        val=json.loads((folder/"validation.json").read_text())
        assert train["input_sha256"]!=val["input_sha256"] and val["status"]=="passed"
        actual=rows_at(folder/"validation.csv")
        assert total_ticks(actual)==val["device_ticks"]
        assert len(actual)==val["steps"]*val["layers"]*len(OPS)==sum(val["checks"].values())
        assert valid_envelope(profile,actual)==0, name
        parts[name]=profile,cal,val,actual
    out=[]
    for r in sweep:
        name,steps,err=r["workload"],int(r["steps"]),int(r["initial_pim_error_percent"])
        profile,cal,val,actual=parts[name]
        baseline_ns=float(r["paper_ema_device_ms"])*1e6
        original_baseline_ns=float(r["paise_device_ms"])*1e6
        no_wait=dict.fromkeys(OPS,0)
        planned=plan(hw,val,profile,cal,steps,err/100,no_wait)
        resumed=plan(hw,val,None,[],steps,err/100,no_wait)
        assert resumed.routes is None
        if planned.routes is None:
            new_ns=baseline_ns
        else:
            device_ticks=sum(e["common_ticks"]+(e["actual_ticks"]
                             if planned.routes[e["layer"], e["operator"]]=="pim" else e["gpu_ticks"])
                             for e in actual if e["step"]<steps)
            new_ns=device_ticks*1e9/hw.tick_hz
            assert baseline_ns-new_ns+1e-6>=planned.operator_saving_floor_ns-planned.shared_reserve_ns
        price=planned.host_reserve_ns
        known_reuse=16
        charge=profile.cost_ns/known_reuse
        selected_16=planned.routes is not None and charge<planned.net_floor_ns
        out.append(summarize(dict(workload=name,model=r["model"],steps=steps,initial_pim_error_percent=err,
                                 device_base_ns=baseline_ns,device_guarded_ns=new_ns,
                                 original_gate_shared_vs_paper_ema=float(r["shared_vs_paper_ema"]),
                                 guarded_device_vs_paper_ema=baseline_ns/new_ns,
                                 guarded_with_budget_vs_paper_ema=baseline_ns/(new_ns+price),
                                 guarded_device_vs_paise=original_baseline_ns/new_ns,
                                 guarded_no_profile_vs_paper_ema=1.,
                                 charge_calibration_16_reuses=selected_16,
                                 guarded_with_budget_and_calibration_16=(
                                     baseline_ns/(new_ns+price+charge) if selected_16 else 1.)),
                             planned,price))
    return out,parts


def closed_loop(hw, gpt_case):
    profile,cal,meta,_=gpt_case
    horizons=load_csv(PAY/"measured/horizons.csv")
    out=[]
    controls={}
    for case,(root,tag) in PRESSURES.items():
        base=root/f"{tag}-paper_ema"
        guard=root/f"{tag}-gate_shared"
        config=json.loads((base/"run-config.json").read_text())
        gconfig=json.loads((guard/"run-config.json").read_text())
        assert config["bias"]==gconfig["bias"] and config["gpu_penalties"]==gconfig["gpu_penalties"]
        assert tuple(config[k] for k in SIGNATURE[:4])==profile.signature[:4]
        result0,result1=(json.loads((d/f"{a}.json").read_text()) for d,a in ((base,"paper_ema"),(guard,"gate_shared")))
        assert all(result0[k]==result1[k] for k in
                   ("input_sha256","warmup_ticks","initialization","steps","batch","capacity","tick_hz","layout_rows"))
        assert result0["input_sha256"]!=json.loads((BASE/"gpt2-b1-c128/calibration.json").read_text())["input_sha256"]
        r0,r1=(rows_at(d/f"{a}.csv") for d,a in ((base,"paper_ema"),(guard,"gate_shared")))
        assert [((r["step"],r["layer"],r["operator"]),r["gpu_ticks"]) for r in r0]==[
                ((r["step"],r["layer"],r["operator"]),r["gpu_ticks"]) for r in r1]
        assert total_ticks(r0)==result0["device_ticks"] and total_ticks(r1)==result1["device_ticks"]
        assert result0["status"]==result1["status"]=="passed"
        assert result0["layout_rows"]==meta["layout_rows"]
        assert all(r["device"]=="gpu" for r in r0)
        assert valid_envelope(profile,r1)==0,case
        for row in horizons:
            if row["case"]!=case or row["status"]!="paired_live_prefix" or not int(row["probes"]):
                continue
            steps=int(row["steps"])
            proposed=plan(hw,meta,profile,cal,steps,config["bias"],config["gpu_penalties"])
            a=[e for e in r0 if e["step"]<steps]
            b=[e for e in r1 if e["step"]<steps] if proposed.routes is not None else a
            ns=1e9/hw.tick_hz
            old,new=total_ticks(a)*ns,total_ticks(b)*ns
            assert abs(old-float(row["static_device_ns"]))<1e-5
            if proposed.routes is not None:
                assert all(e["device"]==proposed.routes[e["layer"],e["operator"]] for e in b)
                assert abs(new-float(row["gate_device_ns"]))<1e-5
                assert (sum(e["common_ticks"] for e in b)-sum(e["common_ticks"] for e in a))*ns <= proposed.shared_reserve_ns
                assert old-new+1e-6>=proposed.operator_saving_floor_ns-proposed.shared_reserve_ns
                controls[case,steps]=(config,proposed,a,b)
            out.append(summarize(dict(case=case,steps=steps,device_base_ns=old,device_guarded_ns=new,
                                     device_speedup=old/new,with_host_reserve_speedup=old/(new+proposed.host_reserve_ns)),
                                 proposed,proposed.host_reserve_ns))
    assert len(out)==44
    return out,controls


def main():
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=False)
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    rows,parts=native(hw)
    past=load_csv(BASE/"archive-grid/summary.csv")
    archived=[dict(workload=r["case"],model=r["model"],bias=r["bias"],device_ema_ms=r["decode_ms"],
                   guarded_device_ms=r["decode_ms"],guardian_reason="ema_without_matched_profile",ratio=1.)
              for r in past if r["policy"]=="paper_ema"]
    assert len(archived)==21
    pressure,controls=closed_loop(hw,parts["gpt2-b1-c128"])
    save_csv(dest/"native.csv",rows)
    save_csv(dest/"archived.csv",archived)
    save_csv(dest/"closed-loop.csv",pressure)
    assert min(r["guarded_with_budget_vs_paper_ema"] for r in rows)>=1.
    assert min(r["guarded_with_budget_and_calibration_16"] for r in rows)>=1.
    assert min(r["with_host_reserve_speedup"] for r in pressure)>=1.
    # Explicit fault path checks cover unsupported keys and an unknown horizon.
    p,c,v,_=parts["gpt2-b1-c128"]
    assert plan(hw,v|{"capacity":v["capacity"]+1},p,c,32,-.99,dict.fromkeys(OPS,0)).routes is None
    assert plan(hw,v,p,c,None,-.99,dict.fromkeys(OPS,0)).routes is None
    assert plan(hw,v,p,c,32,-.99,dict.fromkeys(OPS,0),cached_dispatch=False).routes is None
    print("native",len(rows),"enabled",sum(r["decision"]=="fixed_placement" for r in rows))
    print("archived",len(archived),"same original EMA")
    print("physical prefixes",len(pressure),"enabled",sorted(controls))
    for table,metrics in ((rows,("guarded_device_vs_paper_ema","guarded_with_budget_vs_paper_ema",
                                 "guarded_device_vs_paise","guarded_with_budget_and_calibration_16")),
                         (pressure,("device_speedup","with_host_reserve_speedup"))):
        for metric in metrics:
            hi=max(table,key=lambda x:x[metric])
            lo=min(r[metric] for r in table)
            print(metric,lo,hi[metric],hi.get("workload",hi.get("case")),hi["steps"],
                  hi.get("initial_pim_error_percent"),hi["min_reuses_if_new_calibration"])


if __name__=="__main__":
    main()
