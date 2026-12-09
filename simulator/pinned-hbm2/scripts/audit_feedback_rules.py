#!/usr/bin/env python3
"""Trace-backed formula audit; native fragments remain distinct from full AR.

No new gem5 run, latency perturbation or policy probe is introduced. Literal
rules and the existing R2C2 implementation are all reported, never substituted
for one another. Added positive control service is a declared resource model.
"""
import argparse,csv,hashlib,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src")]
from paise.feedback_rule_study import feedback_score
from paise.r2c2_feedback import EMAFeedback
from paise.hardware import Hardware
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def csvread(p):
    with Path(p).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument("--plan",required=True);p.add_argument("--output",required=True)
    a=p.parse_args();plan=read(a.plan);out=Path(a.output);out.mkdir(exist_ok=False)
    for path,h in plan["artifact_sha256"].items():
        if sha(path)!=h:raise ValueError("frozen source trace changed")
    hw=Hardware(ROOT/plan["hardware"]);hz=hw.tick_hz
    decision_fee=hw.cost(32,8,8,1,descriptor=False).upper_ticks
    r=plan["window"];observe_fee=hw.cost((r+2)*8,24,r+12,1,descriptor=False).upper_ticks
    rows=[];trace=[];proof=[]
    for point in plan["points"]:
        ds=Path(point["static"]);dn=Path(point["online"]);static=read(ds/"result.json");native=read(dn/"result.json")
        assert static["status"]==native["status"]=="passed"
        for key in ("batch","context","capacity","seed","bias","samples","tick_hz","hardware_sha256",
                    "input_sha256","reference_sha256","initialization_ticks","warmup_ticks"):
            assert static[key]==native[key],"mismatched native control: "+key
        obs=[e for e in csvread(ds/"observations.csv") if e["phase"]=="evaluation"]
        nativeobs=[e for e in csvread(dn/"observations.csv") if e["phase"]=="evaluation"]
        assert len(obs)==len(nativeobs)==2*static["samples"]
        steps={int(e["stage_step"]):e for e in csvread(ds/"steps.csv") if e["phase"]=="evaluation"}
        pd=read(ds/"paper-decisions.json");coeff=pd["plans"][str(pd["actual_horizon"])]["allocation"]["coefficients"]
        u={("AS" if c["operator"]=="attention_scores" else "AV"):float(c["incentive_ticks"]) for c in coeff}
        shared=sum(int(e["total_ticks"]) for e in steps.values())-sum(int(e["actual_ticks"]) for e in obs)
        assert shared>=0 and sum(int(e["total_ticks"]) for e in steps.values())==static["evaluation_ticks"]
        native_by_key={(int(e["stage_step"]),e["operator"]):e for e in nativeobs}
        native_replay_match=True
        for rule in ("static","prose_multiply","algorithm1_subtract","r2c2_per_call"):
            states={op:EMAFeedback(plan["smoothing"],plan["window"]) for op in ("AS","AV")}
            decisions=Counter();observations=0;service=shared;control=0;matches=True
            for e in obs:
                step=int(e["stage_step"]);op=e["operator"];P=float(e["prediction_base"]);G=int(e["gpu_cost_ticks"])
                state=states[op];eta=state.eta
                score=feedback_score(rule,u[op],P,G,eta)
                selected="pim" if score>0 else "gpu"
                if selected=="pim" and e["resource"]!="pim":
                    raise ValueError("missing counterfactual PIM measurement; do not use zero/oracle")
                actual=int(e["actual_ticks"]) if selected=="pim" else G
                service+=actual;control+=decision_fee;decisions[op+"_"+selected]+=1
                if rule!="static" and selected=="pim":
                    state.observe(actual,P);observations+=1;control+=observe_fee
                if rule=="r2c2_per_call":
                    n=native_by_key[(step,op)]
                    matches=matches and n["resource"]==selected and abs(float(n["eta_after"])-state.eta)<1e-10
                trace.append(dict(point=point["id"],rule=rule,step=step,operator=op,
                    static_incentive=u[op],P0=P,G=G,eta_before=eta,score=score,resource=selected,
                    observed_actual=actual,eta_after=state.eta,observations=state.observations,updates=state.updates))
            if rule=="r2c2_per_call":
                native_replay_match=matches
                assert matches,"replay cannot reproduce actual original controller decisions/state"
            row=dict(point=point["id"],rule=rule,batch=static["batch"],context=static["context"],tasks=static["samples"],
                bias=static["bias"],device_block_us=service/hz*1e6,control_estimate_us=control/hz*1e6,
                with_control_us=(service+control)/hz*1e6,
                PIM_AS=decisions["AS_pim"],PIM_AV=decisions["AV_pim"],feedback_observations=observations,
                EMA_updates=sum(s.updates for s in states.values()),eta_AS=states["AS"].eta,eta_AV=states["AV"].eta,
                native_decisions_reproduced=matches if rule=="r2c2_per_call" else "")
            rows.append(row)
        # Preserve the actual native-online time as a separate datum. A replay
        # holds static-path service/maintenance fixed and is NOT a new simulation.
        raw=native["evaluation_ticks"];calls=native["feedback_observe_calls"]
        fee=len(nativeobs)*decision_fee+calls*observe_fee
        benefit=static["evaluation_ticks"]-raw
        rows.append(dict(point=point["id"],rule="r2c2_native_history_plus_control_model",batch=native["batch"],
            context=native["context"],tasks=native["samples"],bias=native["bias"],device_block_us=raw/hz*1e6,
            control_estimate_us=fee/hz*1e6,with_control_us=(raw+fee)/hz*1e6,
            PIM_AS=native["resources"]["AS"].get("pim",0),PIM_AV=native["resources"]["AV"].get("pim",0),
            feedback_observations=calls,EMA_updates=sum(v["updates"] for v in native["controller"].values()),
            eta_AS=native["controller"]["AS"]["eta"],eta_AV=native["controller"]["AV"]["eta"],native_decisions_reproduced=True))
        proof.append(dict(point=point["id"],source_static=str(ds),source_online=str(dn),
            native_decisions_and_eta_reproduced=native_replay_match,
            actual_native_device_saving_us=benefit/hz*1e6,
            break_even_extra_ns_per_feedback=None if calls==0 else benefit/hz*1e9/calls,
            no_observation_blindspot=calls==0,static_checks=static["checks"],online_checks=native["checks"],
            input_sha256=static["input_sha256"],
            boundary="single-layer fixed-context AS/Softmax/AV tasks; not generated full-LLM tokens",
            replay_vs_native_time_delta_ticks=next(v for v in rows if v["point"]==point["id"] and v["rule"]=="r2c2_per_call")["device_block_us"]*hz/1e6-raw))
    for p,items in (("summary.csv",rows),("decisions.csv",trace)):
        with (out/p).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    report=dict(status="passed_formula_and_native_trace_audit",rows=rows,proof=proof,
        mathematical_result="eta>0 implies sign(eta*u_static)=sign(u_static); literal prose cannot change placement",
        scale_warning="Algorithm1 uses the existing aggregate PAISE incentive and per-call T_static as stated here; no silent normalization. Paper must settle the incentive/time horizon.",
        all_rules_reported=True,paper_formula_selected=False,native_rerun=False,
        control_price=dict(decision_ticks=decision_fee,observe_ticks=observe_fee,source="same existing architectural GPU-like control resource model; not measured deployment latency"),
        uncertainty="Unknown target controller implementation; also report break-even fee. Stationary replay is not a claim of exact counterfactual bank/refresh history.",
        formal_three_mechanism_completed=False,plan_sha256=sha(a.plan),
        source_sha256=sha(__file__))
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"proof":proof,"rows":rows}))
    return 0
if __name__=="__main__":raise SystemExit(main())
