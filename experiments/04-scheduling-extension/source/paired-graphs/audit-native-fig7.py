"""Reconcile Fig. 7 normalization and payback with complete R32 timing traces."""
from collections import Counter
import argparse
import csv
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "scheduling-scale-20261122-3B8ksf"
HZ = 1_200_000_000_000
DEVICE_MS = 1e3 / HZ


def read_json(file):
    return json.loads(file.read_text())


def read_csv(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def milestones(rows, charge_ticks):
    """Charge additional work once, with the running physical plan held fixed."""
    losses = [1-(r["candidate_total_ticks"]+charge_ticks)/r["ema_total_ticks"] for r in rows]

    def first_threshold(threshold):
        return next((i for i, gain in enumerate(losses, 1) if gain >= threshold), None)

    first_sustained_within_one = next(
        (i for i in range(1,len(losses)+1) if min(losses[i-1:])>=-.01), None)
    first_sustained_five = next(
        (i for i in range(1,len(losses)+1) if min(losses[i-1:])>=.05), None)
    return dict(extra_control_or_probing_ticks=charge_ticks,
                first_break_even_steps=first_threshold(0),
                first_five_percent_steps=first_threshold(.05),
                first_sustained_within_1pct_steps=first_sustained_within_one,
                first_sustained_at_least_5pct_steps=first_sustained_five,
                r32_latency_reduction=losses[-1],worst_latency_reduction=min(losses))


def point(model,batch,context,steps,old,static,new):
    if min(old,static,new)<=0 or static>old:
        raise ValueError("Invalid total time or static control accounting")
    return dict(model=model,batch=batch,initial_context=context,output_steps=steps,
                completed_tasks=batch*steps,last_context=context+steps-1,
                paise_reconstructed_ticks=static,ema_total_ticks=old,candidate_total_ticks=new,
                paise_reconstructed_ms=static*DEVICE_MS,ema_total_ms=old*DEVICE_MS,
                candidate_total_ms=new*DEVICE_MS,ema_normalized_to_paise=old/static,
                candidate_normalized_to_paise=new/static,latency_reduction_vs_ema=1-new/old,
                extra_ms_to_retain_five_pct=(.95*old-new)*DEVICE_MS)


def round_ticks(milliseconds):
    return round(milliseconds/DEVICE_MS)


def audit_gpt():
    sealed=read_json(HERE/"gpt-full-paired-verified.json")
    native=HERE/"gpt-native"
    gpt=read_json(native/"result.json")
    init=read_json(native/"initialization.json")
    traces=[json.loads(x) for x in (native/"steps.jsonl").read_text().splitlines()]
    ref_folder=PREVIOUS/"gpt-b16-full/paper-ema"
    reference=read_csv(ref_folder/"tokens.csv")
    shape=sealed["shape"]
    if (sealed["status"]!="passed" or not sealed["compact_AS_both_clear_5pct"] or
            (shape["batch"],shape["steps"],shape["layers"])!=(16,32,12) or
            len(traces)!=32 or len(reference)!=32):
        raise ValueError("Need complete matching GPT pair")
    ledger_baseline=Counter({r["category"]:int(r["duration_ticks"]) for r in read_csv(ref_folder/"components.csv")
                             if r["phase"]=="decode"})
    if set(ledger_baseline)!={"gpu_compute","kv_update"}:
        raise ValueError("Static PAISE and original cannot share this all-GPU ledger")
    replay_case=[r for r in read_csv(HERE/"guarded-menu-routine/all-cases.csv")
                 if (r["model"],r["batch"],r["context"],r["output_steps"])==("gpt2_small","16","480","32")]
    peer,=replay_case
    if peer["paise_ticks"]!=peer["manuscript_ticks"]:
        raise ValueError("Independent reconstruction no longer has a shared all-GPU placement")
    layout=Counter(init["categories"])
    control=round(init["host_admission_ns"]*HZ/1e9)
    old=0
    new=sum(layout.values())+control
    ledger=layout.copy()
    rows=[]
    if sum(layout.values())!=init["native_ticks"]:
        raise ValueError("GPT startup ledger does not close")
    for i,(entry,row) in enumerate(zip(reference,traces,strict=True)):
        if (row["step"]!=i or row["context"]!=shape["context"]+i or row["decoded_tokens"]!=16 or
                row["verified_native_queries"]!=24 or row["ticks"]!=sum(row["components"].values())):
            raise ValueError("Incomplete original GPT trace")
        old+=int(entry["duration_ticks"])
        new+=row["ticks"]
        ledger.update(row["components"])
        rows.append(point("gpt2_small",16,shape["context"],i+1,old,old,new))
    ledger.update(control_cpu=control)
    if (old!=sum(ledger_baseline.values()) or new!=sum(ledger.values()) or
            new!=round_ticks(gpt["candidate_total_with_control_ms"])):
        raise ValueError("GPT total does not match archived timing")
    return rows,ledger_baseline,ledger,Counter(),layout,control


def audit_llama():
    replay=HERE/"exact-layer-replay"
    sample=read_json(replay/"native-layer-timing.json")
    total=read_json(replay/"llama-r32-native-timing-composition.json")
    shape=sample["shape"]
    layers=shape["layers"]
    if ((shape["batch"],shape["context"],shape["steps"],layers)!=(8,1024,32,32) or
            sample["status"]!="passed" or sample["exact_witnesses"]<6):
        raise ValueError("Insufficient independent full R32 native time witnesses")
    legacy,trial=(sample["layer_device_receipt"][arm] for arm in ("manuscript-ema","dual-prefix"))
    gpu_edge=total["arms"]["manuscript-ema"]["r2_boundary_ticks"]//2
    if (2*gpu_edge!=total["arms"]["dual-prefix"]["r2_boundary_ticks"] or
            len(legacy["steps"])!=len(trial["steps"]) or len(trial["steps"])!=shape["steps"]):
        raise ValueError("Unmatched Llama work")
    old_setup=Counter({k:v*layers for k,v in legacy["setup"].items()})
    new_setup=Counter({k:v*layers for k,v in trial["setup"].items()})
    a=old_setup.copy()
    b=new_setup.copy()
    rows=[]
    for step,(ref,alt) in enumerate(zip(legacy["steps"],trial["steps"],strict=True)):
        state,=ref["feedback"]
        ops=ref["operations"]
        scheduler=ops["attention_scores.placement"]+ops["attention_scores.feedback"]
        if (ref["step"]!=step or alt["step"]!=step or ref["context"]!=shape["context"]+step or
                ref["context"]!=alt["context"] or ref["pim_checks"]!=1 or alt["pim_checks"]!=2 or
                state["resource"]!="pim" or state["operator"]!="attention_scores" or
                state["static_incentive_ticks"]<=0 or "attention_values" not in ops or
                scheduler!=ref["timing"]["scheduler"] or alt["feedback"]):
            raise ValueError("Static placement would differ from the recorded EMA placement")
        for target,record in ((a,ref),(b,alt)):
            target.update({k:v*layers for k,v in record["timing"].items()})
            target.update(gpu_compute=gpu_edge)
        a_all=sum(a.values())
        rows.append(point("llama2_7b",8,shape["context"],step+1,a_all,a_all-a["scheduler"],sum(b.values())))
    if (sum(a.values())!=round_ticks(total["arms"]["manuscript-ema"]["total_device_ms"]) or
            sum(b.values())!=round_ticks(total["arms"]["dual-prefix"]["total_device_ms"])):
        raise ValueError("Time composition does not match witnessed totals")
    return rows,a,b,old_setup,new_setup,0


def report(envelope, additional_budget):
    rows,a,b,a_setup,b_setup,control=envelope
    last=rows[-1]
    saving=last["ema_total_ticks"]-last["candidate_total_ticks"]
    phases=[dict(category=k,ema_ms=a[k]*DEVICE_MS,candidate_ms=b[k]*DEVICE_MS,
                 saved_ms=(a[k]-b[k])*DEVICE_MS)
            for k in sorted(a.keys() | b.keys())]
    if sum(a.values())-sum(b.values())!=saving:
        raise ValueError("Per-phase savings do not sum to the fixed output comparison")
    return dict(total_at_r32=last,phases=phases,first_load_ema_ms=sum(a_setup.values())*DEVICE_MS,
                first_load_candidate_ms=sum(b_setup.values())*DEVICE_MS,
                measured_candidate_control_included_ms=control*DEVICE_MS,
                fixed_plan_observed_prefix=milestones(rows,0),
                fixed_plan_extra_cost_sensitivity=milestones(rows,additional_budget),
                additional_cost_sensitivity_ms=additional_budget*DEVICE_MS)


def main(check):
    gpt,llama=audit_gpt(),audit_llama()
    sensitivity=round(1_172_501*HZ/1e9)
    result=dict(status="passed",clock_ticks_per_second=HZ,comparison={
        "gpt2_small": report(gpt,sensitivity),"llama2_7b": report(llama,sensitivity)},
        notes=(
            "GPT uses both full native time ledgers for one input and includes its measured candidate host charge.",
            "Llama is a 32-layer timing composition from six isolated R32 layer witnesses and matched GPU edges. "
            "It excludes host control from the main device result and tests it as extra cost.",
            "PAISE uses the same physical baseline layout as the LLM-PTP incumbent. "
            "In Llama the independently reconstructed static route remains AS=PIM and AV=GPU. "
            "Remove only device select and update ticks from the witnessed EMA ledger. "
            "This controls for DLA/ATU hardware paths and is not a copy of a published absolute speedup.",
            "Prefix sensitivity truncates the same R32 plan. "
            "It does not establish behavior after a plan is rebuilt, active batch sizes change or EOS arrives at different positions."
        ))
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(gpt[0][0]))
    writer.writeheader()
    writer.writerows(gpt[0]+llama[0])
    artifacts={"native-fig7-and-payback.csv": stream.getvalue().encode(),
               "native-fig7-and-payback.json": (json.dumps(result,indent=2)+"\n").encode()}
    for filename, content in artifacts.items():
        target=HERE/filename
        if check:
            if target.read_bytes()!=content:
                raise ValueError(f"Published artifact does not match audited timing: {target}")
        else:
            with target.open("xb") as f:
                f.write(content)
    for model,r in result["comparison"].items():
        print(model, r["total_at_r32"], r["fixed_plan_observed_prefix"],
              r["fixed_plan_extra_cost_sensitivity"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    main(p.parse_args().check)

