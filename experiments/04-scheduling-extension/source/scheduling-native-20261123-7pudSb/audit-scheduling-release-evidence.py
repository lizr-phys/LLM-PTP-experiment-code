"""Close the scheduling comparison and publish the manuscript Fig. 7 speedup direction."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
from hashlib import file_digest
from io import StringIO
import json
from math import exp,isclose
from pathlib import Path
from runpy import run_path


HERE=Path(__file__).resolve().parent
HZ=1_200_000_000_000
MAIN_NAMES=("paise","ema","early_stop","same_info_ema","candidate")
INPUTS=("gpt-c512-r64/input-1","gpt-c512-r64/input-2",
        "llama-c1024-r200-graphs/seed-93611","llama-c1024-r200-graphs/seed-93629")


def load(p):
    return json.loads((HERE/p).read_text())


def checksum(p):
    with (HERE/p).open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def require_exit(*files):
    if any((HERE/name).read_text().strip()!="0" for name in files):
        raise ValueError("A required experiment has no successful terminal receipt")


def cross_model():
    mod=run_path(str(HERE/"audit-scheduling-cross-model.py"))
    capture=StringIO()
    with redirect_stdout(capture):
        mod["main"](None)
    data=json.loads(capture.getvalue())
    arms=data["baseline_and_candidate_full_pairs"]
    if (data["status"]!="passed" or len(arms)!=4
            or not data["primary_two_models_two_pairs_at_least_five_pct"]
            or not all(data["additional_controls"].values())
            or [row["layers"] for row in arms]!=[12,12,32,32]
            or [row["task_count"] for row in arms]!=[1024,1024,1600,1600]
            or len({row["input_key"] for row in arms})!=4):
        raise ValueError("Incomplete qualified paired evidence")
    return data


def quality_check():
    result=[]
    for i in (1,2):
        folder=Path("gpt-c512-r64-true-continuations")/f"input-{i}"
        summary=load(folder/"summary.json")
        numerical=load(f"gpt-c512-r64/input-{i}/config.json")
        source="audit-gpt-r64-true-continuations.py"
        with (HERE/folder/"per-token.csv").open(newline="") as f:
            raw=list(csv.DictReader(f))
        complete={(k,t) for k in range(1,17) for t in range(1,65)}
        seen={(int(r["sequence"]),int(r["step"])) for r in raw}
        if (summary["status"]!="passed" or summary["layers"]!=12 or seen!=complete or len(raw)!=1024
                or any(int(r["input"])!=i for r in raw)
                or summary["prompt_kv_sha256"]!=numerical["prompt_kv_sha256"]
                or summary["weights_sha256"]!=numerical["model_checkpoint_sha256"]
                or summary["source_sha256"]!=checksum(source)):
            raise ValueError("The quality result did not use the accepted prompt and weight identity")
        before=sum(float(r["baseline_nll"]) for r in raw)/len(raw)
        after=sum(float(r["candidate_nll"]) for r in raw)/len(raw)
        max_gap=max(raw,key=lambda r:float(r["max_logit_gap"]))
        matches=sum(int(r["argmax_agreement"]) for r in raw)
        if (exp(before)!=summary["perplexity"]["baseline"]
                or exp(after)!=summary["perplexity"]["candidate"]
                or exp(after-before)-1!=summary["relative_perplexity_change"]
                or matches!=summary["matched_argmax"]):
            raise ValueError("The raw scoring rows disagree with the report")
        result.append(dict(input=i,outputs=len(raw),perplexity_before=exp(before),perplexity_after=exp(after),
                           perplexity_change_fraction=exp(after-before)-1,matched_argmax=matches,
                           worst_logged_position=max_gap,source_sha256=checksum(folder/"per-token.csv"),
                           token_history_sha256=summary["normalized_tokens_sha256"]))
    if result[0]["token_history_sha256"]==result[1]["token_history_sha256"]:
        raise ValueError("The two scoring batches must be independent spans")
    return result


def handoff_check():
    folder=Path("llama-c1024-r200-graphs/key-pack-handoff")
    first=load(folder/"checkpoint-receipt.json")
    last=load(folder/"finished.json")
    if (last["status"]!="passed" or first["last_complete_layer"]!=last["previous_layer"]
            or last["previous_layer"]+last["optimized_layers"]!=32
            or last["actual_fast_key_updates"]!=dict.fromkeys(("1280","2048"),last["optimized_layers"]*200)
            or first["checkpoint_sha256"]!=checksum(folder/"start-layer.npz")
            or last["final_comparison_sha256"]!=checksum(INPUTS[-1]+"/comparison.json")):
        raise ValueError("Incomplete checkpoint provenance or missing fast-path K updates")
    return dict(start_checkpoint=first,validated_continuation=last)


def main_ledgers(pairs,replays):
    gpt_replay=next(r for r in replays if r["model"]=="gpt2_small")
    sampled=load("llama-r200-sampled-grid/baselines.json")
    same_info=load("llama-c1024-r200-whole-av/repriced.json")
    names=("reconstructed_paise","manuscript_ema","eight_stop","candidate")
    if (same_info["status"]!="passed" or same_info["depth"]!=32 or same_info["steps"]!=200
            or any(same_info["request_ticks"][key]!=sampled["request_ticks"][other]
                   for key,other in (("paise","reconstructed_paise"),("ema","manuscript_ema"),("hybrid","candidate")))):
        raise ValueError("The completed native control does not use the qualifying main timing envelope")
    llama_ticks=dict(zip(("paise","ema","early_stop","candidate"),
                         (sampled["request_ticks"][key] for key in names),strict=True))
    llama_ticks["same_info_ema"]=same_info["request_ticks"]["same_info_ema"]
    trials=[]
    for case,source in zip(pairs,INPUTS,strict=True):
        raw=load(source+"/comparison.json")
        if case["model"]=="gpt2_small":
            common=sum(raw["prompt_ticks"].values())
            delay=dict.fromkeys(MAIN_NAMES[:-1],case["paise_ticks"])
            compare=gpt_replay["whole_ticks"]
            if any(compare[method]!=delay[method] for method in MAIN_NAMES[:-1]):
                raise ValueError("The four GPT-2 reference policy prices are not shared")
            delay["candidate"]=case["candidate_ticks"]
            en="Pretrained full numeric graphs and sampled PIM timing. All reference policies select GPU at this shape."
        else:
            common=sum(raw["prefill_phases"].values())
            delay=llama_ticks.copy()
            if common!=same_info["shared_prefill_ticks"]:
                raise ValueError("The phase definitions changed for the same-information control")
            en="Fixed-input full-width numeric graphs with native PIM phase prices. Same-info costs from native whole-AV probes plus replay."
        if (delay["candidate"]!=case["candidate_ticks"] or delay["ema"]!=case["baseline_ticks"]
                or delay["paise"]!=case["paise_ticks"] or 100*delay["candidate"]>95*delay["ema"]):
            raise ValueError("Whole-request row does not meet the original scope and target")
        trials.append(dict(model=case["model"],case=case["case"],batch=case["batch"],context=case["context"],
                           steps=case["steps"],layers=case["layers"],output_positions=case["task_count"],
                           scope=en,common_prefill_ticks=common,whole_request_ticks=delay,
                           candidate_request_reduction_vs_ema=1-delay["candidate"]/delay["ema"],
                           candidate_request_reduction_vs_same_info=1-delay["candidate"]/delay["same_info_ema"]))
    return trials


def fact_row(writer,scope,mode,model,b,c,r,case,method,total,baseline):
    ratio=baseline/total
    latency=total/baseline
    if min(total,baseline)<=0 or not isclose(ratio*latency,1.,rel_tol=1e-15):
        raise ValueError("Invalid Figure 7 denominator")
    writer.writerow((scope,mode,model,b,c,r,case,method,total,baseline,f"{ratio:.9f}",f"{latency:.9f}"))


def main(dst):
    require_exit("gpt-c512-r64/case-0.exit","gpt-c512-r64/case-1.exit",
                 "llama-c1024-r200-graphs/seed-93611.exit","llama-c1024-r200-graphs/seed-93629.exit",
                 "llama-r200-key-pack-handoff.exit","llama-r200-whole-av.exit","gpt-r64-continuation-quality.exit",
                 "gpt-c512-r64-true-continuations/input-1.exit","gpt-c512-r64-true-continuations/input-2.exit")
    cross=cross_model()
    quality=quality_check()
    handoff=handoff_check()
    replays=cross["whole_request_fig7_and_oracle_replay"]
    trials=main_ledgers(cross["baseline_and_candidate_full_pairs"],replays)
    regular=cross["regular_and_negative_cases"]
    if regular["routine_cells"]!=30 or regular["worst_ordinary_whole_request"]>.01:
        raise ValueError("Ordinary regression gate did not satisfy the requested limit")
    summary=dict(status="passed",qualifying_full_pairs=trials,legal_oracle_holdout_reports=replays,
                 ordinary_and_negative=regular,gpt_true_text_quality=quality,layer_10_handoff=handoff,
                 figure_7_y_axis="Speedup (PAISE / LLM-PTP)",
                 figure_7_formula="static_PAISE_time / method_time",
                 normalized_time_formula="method_time / static_PAISE_time",
                 latency_reduction_formula="1 - method_time / EMA_time",
                 sources_sha256={p:checksum(p) for p in ("audit-scheduling-release-evidence.py",
                     "llama-c1024-r200-whole-av/repriced.json","llama-r200-sampled-grid/baselines.json",
                     "request-boundary/request-boundary.json","cold-admission-matrix.csv")})
    dst.mkdir()
    with (dst/"decision-evidence.json").open("x") as f:
        json.dump(summary,f,indent=2)
        f.write("\n")
    with (dst/"fig7-decoding-and-request.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("evidence","metric_scope","model","batch","context","steps","input","method",
                         "method_ticks","paise_ticks","speedup_vs_paise_fig7","normalized_time_vs_paise"))
        for trial in trials:
            keys=[trial[k] for k in ("model","batch","context","steps","case")]
            times=trial["whole_request_ticks"]
            for mode,remove in (("decode_plus_layout",trial["common_prefill_ticks"]),("whole_request",0)):
                for method in MAIN_NAMES:
                    fact_row(writer,"validated_primary_scope",mode,*keys,method,
                             times[method]-remove,times["paise"]-remove)
        for row in replays:
            keys=[row[k] for k in ("model","batch","context","steps")]
            for method,total in row["whole_ticks"].items():
                fact_row(writer,"independent_holdout_oracle_replay","whole_request",*keys,"holdout",method,
                         total,row["whole_ticks"]["paise"])
    print("Four qualifying full numeric pairs and both terminal native and scoring controls checked")
    for t in trials:
        tot=t["whole_request_ticks"]
        pre=t["common_prefill_ticks"]
        print(t["model"],t["case"],'whole reduction',t["candidate_request_reduction_vs_ema"],
              'Fig7 decode speed', (tot["paise"]-pre)/(tot["candidate"]-pre),
              'whole speed',tot["paise"]/tot["candidate"],
              'reduction over same info',t["candidate_request_reduction_vs_same_info"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
