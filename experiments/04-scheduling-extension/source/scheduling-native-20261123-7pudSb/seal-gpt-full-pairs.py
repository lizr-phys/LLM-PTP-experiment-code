"""Verify the complete GPT-2 native trials and their actual paired workloads."""
from collections import Counter
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import fmean

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"scheduling-scale-20261122-3B8ksf"
HZ=1_200_000_000_000
BATCH,CONTEXT,STEPS,LAYERS=16,480,32,12


def load(file):
    return json.loads(file.read_text())


def sha(file):
    with file.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def ticks(folder):
    with (folder/"tokens.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    if [int(row["token"]) for row in rows]!=list(range(STEPS)):
        raise ValueError(f"Unexpected decode extent in {folder}")
    return [int(row["duration_ticks"]) for row in rows]


def read_jsonl(file):
    data=[json.loads(line) for line in file.read_bytes().splitlines()]
    if [row["step"] for row in data]!=list(range(STEPS)):
        raise ValueError(f"Incomplete 32-step result in {file}")
    return data


def verified_status(file):
    if file.read_text().strip()!="0":
        raise ValueError(f"Run did not exit successfully: {file}")


def assert_shape(model):
    if tuple(model[k] for k in ("batch","context","steps"))!=(BATCH,CONTEXT,STEPS):
        raise ValueError("Different effective inference task")


def compact_archive():
    verified_status(PRIOR/"gpt-b16-full.exit")
    root=PRIOR/"gpt-b16-full"
    inp=load(root/"inputs.json")
    report=load(PRIOR/"gpt-b16-full.audit.json")
    if report["status"]!="passed" or report["inputs"]!=inp or report["total_output_tokens"]!=BATCH*STEPS:
        raise ValueError("Archived native pair lacks complete paired inputs")
    per_arm={}
    for mark in ("paper-ema","candidate"):
        case=root/mark
        r=load(case/"result.json")
        if any(r[k]!=v for k,v in dict(model="gpt2_small",batch=BATCH,context=CONTEXT,
             output_steps=STEPS,decode_input_sha256=inp["decode_input_sha256"]).items()):
            raise ValueError("A previous compact-AS arm used a different workload")
        audited=report["arm_timings"][mark]
        decode=ticks(case)
        if sum(decode)!=r["simulated_ticks"] or audited["pim_checks"]!=(0 if mark=="paper-ema" else LAYERS*STEPS):
            raise ValueError("Missing native queries or clock closure")
        native=r["simulated_ticks"]+r["initialization_ticks"]
        if native!=sum(audited["ledger"].values()):
            raise ValueError("Incomplete archived component ledger")
        per_arm[mark]=dict(total_device_ticks=native,decode=decode,
                          setup_ticks=r["initialization_ticks"],pim_checks=audited["pim_checks"])
    return inp,per_arm


def natural_against_baseline(inp,random_arms):
    verified_status(HERE/"gpt-text-pair.exit")
    root=HERE/"gpt-text-pair"
    summary=load(root/"comparison.json")
    config=load(root/"run-config.json")
    assert_shape(config)
    if summary["status"]!="passed" or config!=summary["config"] or (
            summary["full_layers"],summary["work_tokens"])!=(LAYERS,BATCH*STEPS):
        raise ValueError("Incomplete paired natural-text trial")
    if (config["checkpoint_sha256"]!=inp["weights_sha256"] or
            config["decode_sha256"]==inp["decode_input_sha256"] or
            config["prompt_sha256"]==inp["prompt_sha256"] or
            config["text_manifest_sha256"]!=sha(HERE/"gpt-text/inputs.json")):
        raise ValueError("The independently paired natural-text input is not verified")
    rows=[]
    for dirname,summary_name,random_name in (("manuscript-ema","original","paper-ema"),
                                                         ("compact-as","candidate","candidate")):
        d=root/dirname
        saw=read_jsonl(d/"steps.jsonl")
        checked=0 if dirname=="manuscript-ema" else LAYERS
        if any(r["context"]!=CONTEXT+i or r["checks"]!=checked or
               len(r["argmax"])!=BATCH or len(r["nll"])!=BATCH or
               not all(math.isfinite(x) for x in r["nll"]) or
               sum(r["parts"].values())!=r["ticks"] for i,r in enumerate(saw)):
            raise ValueError(f"Invalid paired work in {dirname}")
        result=load(d/"result.json")
        parts=Counter()
        for r in saw:
            parts.update(r["parts"])
        if result["status"]!="passed" or result["decode_ticks"]!=dict(parts):
            raise ValueError("Native natural-text component receipts do not close")
        if any(result[k]!=v for k,v in summary[summary_name].items()):
            raise ValueError("A summary disagrees with its original per-arm result")
        prior=random_arms[random_name]
        if ([r["ticks"] for r in saw]!=prior["decode"] or
                result["total_device_ticks"]!=prior["total_device_ticks"] or
                sum(result["setup_ticks"].values())!=prior["setup_ticks"]):
            raise ValueError("Device timing equality across paired inputs did not hold")
        rows.append(saw)
    matches=sum(a==b for old,new in zip(*rows,strict=True)
                for a,b in zip(old["argmax"],new["argmax"],strict=True))
    nll=[fmean(x for r in arm for x in r["nll"]) for arm in rows]
    if matches!=summary["argmax_matches"] or not math.isclose(nll[1]-nll[0],summary["mean_nll_delta"],abs_tol=2e-13):
        raise ValueError("The per-position result differs from the output summary")
    same=summary["original"]
    new=summary["candidate"]
    return dict(input_sha256=config["decode_sha256"],tokens_per_arm=BATCH*STEPS,
                native_checks=summary["candidate"]["native_pim_checks"],
                baseline_total_with_control_ms=same["total_plus_host_ms"],
                candidate_total_with_control_ms=new["total_plus_host_ms"],
                recorded_relative_latency_reduction=1-new["total_plus_host_ms"]/same["total_plus_host_ms"],
                conservative_baseline_device_ms=same["total_device_ticks"]*1e3/HZ,
                conservative_relative_latency_reduction=1-new["total_plus_host_ms"]/(same["total_device_ticks"]*1e3/HZ),
                exact_per_step_ticks_matching_archived_input=STEPS,matching_argmax_outputs=matches,
                mean_nll_baseline=nll[0],mean_nll_candidate=nll[1],
                relative_perplexity_change=math.expm1(nll[1]-nll[0]))


def dual_native(inp,baseline):
    verified_status(HERE/"gpt-native.exit")
    root=HERE/"gpt-native"
    cold=load(root/"result.json")
    config=load(root/"run-config.json")
    assert_shape(cold)
    if (cold["status"]!="passed" or cold["complete_layers"]!=LAYERS or cold["total_output_tokens"]!=BATCH*STEPS or
         cold["same_work_input_sha256"]!=inp["decode_input_sha256"] or config["inputs"]!=inp):
        raise ValueError("Incomplete native dual-prefix pair")
    prior=read_jsonl(PRIOR/"gpt-full-prefix-once/checkpoint.jsonl")
    live=read_jsonl(root/"steps.jsonl")
    init=load(root/"initialization.json")
    parts=Counter()
    errs=[]
    for step,(a,b) in enumerate(zip(live,prior,strict=True)):
        if (a["context"],a["decoded_tokens"],a["verified_native_queries"],a["model_calls"])!=(
                  CONTEXT+step,BATCH,LAYERS*2,172):
            raise ValueError("The full native graph has incorrect coverage")
        if a["output_hash"]!=b["logits_sha256"] or sum(a["components"].values())!=a["ticks"]:
            raise ValueError("Native and replay numerical outputs or exclusive ledgers disagree")
        parts.update(a["components"])
        errs.append(b["ticks"]/a["ticks"]-1)
    if (dict(parts)!=cold["native_stage_ticks"] or
        sum(init["categories"].values())!=init["native_ticks"] or
        sum(parts.values())+init["native_ticks"]!=cold["native_cold_ticks"] or
        cold["native_pim_checks"]!=2*STEPS*LAYERS):
        raise ValueError("Missing components or physical PIM calls")
    old=baseline["total_device_ticks"]*1e3/HZ
    new=(cold["native_cold_ticks"]+cold["host_admission_ns"]*HZ/1e9)*1e3/HZ
    if not math.isclose(old,cold["baseline_total_ms"]) or not math.isclose(new,cold["candidate_total_with_control_ms"]):
        raise ValueError("Invalid total time normalization")
    return dict(input_sha256=cold["same_work_input_sha256"],tokens_per_arm=BATCH*STEPS,
                native_checks=cold["native_pim_checks"],original_total_ms=old,
                candidate_total_ms=new,relative_latency_reduction=1-new/old,
                matching_argmax_vs_original=cold["reference_argmax_matches"],
                bitwise_output_matches_vs_replay=BATCH*STEPS,
                replay_time_relative_error_min=min(errs),replay_time_relative_error_max=max(errs),
                actual_prepared_host_admission_ns=cold["host_admission_ns"])


def main():
    inputs,random=compact_archive()
    text=natural_against_baseline(inputs,random)
    dual=dual_native(inputs,random["paper-ema"])
    original=random["paper-ema"]["total_device_ticks"]*1e3/HZ
    proposed=random["candidate"]["total_device_ticks"]*1e3/HZ+inputs["planner_ns"]/1e6
    measured=dict(input_sha256=inputs["decode_input_sha256"],tokens_per_arm=BATCH*STEPS,
                  original_total_ms=original,candidate_total_with_control_ms=proposed,
                  conservative_relative_latency_reduction=1-proposed/original,
                  candidate_selector_cpu_ns=inputs["planner_ns"],native_checks=random["candidate"]["pim_checks"])
    result=dict(status="passed",model="gpt2_small",shape=dict(batch=BATCH,context=CONTEXT,steps=STEPS,layers=LAYERS),
                scope="Full pretrained fixed-input decoder, native PIM cycles plus same GPU architectural costs and measured host control",
                excludes_prefill=True,same_compact_AS_two_independent_inputs=[measured,text],
                compact_AS_both_clear_5pct=min(measured["conservative_relative_latency_reduction"],
                    text["conservative_relative_latency_reduction"])>=.05,
                optional_dual_prefix_single_input=dual)
    with (HERE/"gpt-full-paired-verified.json").open("x") as sink:
        json.dump(result,sink,indent=2)
        sink.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

