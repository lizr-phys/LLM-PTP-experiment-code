"""Audit whole-request measurements, fair replay comparisons, and the probe budget."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
TICKS_PER_MS = 1_200_000_000
CONFIGS = (("gpt2_small",16,512,64),("llama2_7b",8,1024,200))
POLICIES = ("paise","ema","early_stop","same_info_ema","oracle","candidate")


def load(path):
    return json.loads((HERE/path).read_text())


def records(path):
    with (HERE/path).open(newline="") as f:
        return list(csv.DictReader(f))


def shape(row):
    return tuple(row[k] for k in ("model","batch","context","steps"))


def completed_pairs():
    gpt = load("gpt-c512-r64/complete-pair-audit.json")
    entries=[]
    if gpt["status"]!="passed" or gpt["natural_prompt_sets"]!=2:
        raise ValueError("Missing verified GPT-2 paired inputs")
    for case in (1,2):
        path=f"gpt-c512-r64/input-{case}"
        raw=load(f"{path}/comparison.json")
        cfg=load(f"{path}/config.json")
        status=(HERE/f"gpt-c512-r64/case-{case-1}.exit").read_text().strip()
        b,c,r,l=(raw[key] for key in ("batch","context","steps","layers"))
        if (status!="0" or (raw["model"],b,c,r)!=CONFIGS[0] or l!=12
                or raw["output_positions_per_arm"]!=b*r
                or any(raw["eos_suppression"].values())
                or raw["candidate_normalized_to_paise"]!=raw["candidate_request_ticks"]/raw["original_request_ticks"]):
            raise ValueError("Invalid GPT-2 whole-request comparison")
        entries.append(dict(model=raw["model"],case=case,status="passed",layers=l,batch=b,context=c,steps=r,
                            task_count=b*r,baseline_ticks=raw["original_request_ticks"],
                            candidate_ticks=raw["candidate_request_ticks"],paise_ticks=raw["original_request_ticks"],
                            matched_argmax=raw["equal_positions"],input_key=cfg["prompts"]["token_file_sha256"],
                            evidence="pretrained autoregressive numeric graph plus native PIM sample prices"))
    llama = run_path(str(HERE/"audit-llama-r200-numeric-pairs.py"))
    capture=StringIO()
    with redirect_stdout(capture):
        llama["main"](None)
    readout=json.loads(capture.getvalue())
    timing = load("llama-r200-sampled-grid/baselines.json")
    for row in readout["numeric_pairs"]:
        cell = dict(model=CONFIGS[1][0],case=row["seed"],status=row["status"],batch=8,context=1024,steps=200,
                    evidence="full-width fixed-history numeric graph plus native PIM sample prices")
        if row["status"]=="passed":
            cell.update(layers=row["layers"],task_count=row["outputs_per_arm"],
                        baseline_ticks=row["old_request_ticks"],candidate_ticks=row["new_request_ticks_with_gate"],
                        paise_ticks=timing["request_ticks"]["reconstructed_paise"],
                        matched_argmax=row["matched_argmax"],input_key=row["input_sha256"])
        else:
            cell["completed_layers"]=row["completed_layers"]
        entries.append(cell)
    for row in entries:
        if row["status"]=="passed":
            a,b=row["baseline_ticks"],row["candidate_ticks"]
            row.update(improvement=1-b/a,fig7_ratio=b/row["paise_ticks"],
                       allowed_extra_ms_for_five_pct=(95*a-100*b)/(100*TICKS_PER_MS),
                       allowed_extra_ms_for_break_even=(a-b)/TICKS_PER_MS)
    for model,*_ in CONFIGS:
        inputs=[r["input_key"] for r in entries if r["model"]==model and r["status"]=="passed"]
        if len(inputs)!=len(set(inputs)):
            raise ValueError("A paired input was mistaken for an independent replication")
    return entries


def fair_replay():
    rowset=load("request-boundary/request-boundary.json")["request_replay_rows"]
    selected=[]
    for config in CONFIGS:
        row,=[r for r in rowset if shape(r)==config]
        decode=row["decode_costs_ticks"]
        full={k:decode[k]+row["shared_prompt_ticks"] for k in POLICIES}
        if full["oracle"]>min(full.values()) or row["effective_output_count"]!=row["batch"]*row["steps"]:
            raise ValueError("The matched oracle is outside the compared feasible menu")
        normalized={k:full[k]/full["paise"] for k in POLICIES}
        if any(normalized[k]!=row["request_normalized_to_paise"][k] for k in POLICIES):
            raise ValueError("Fig. 7 denominator changed between comparison arms")
        old,new,ideal=(full[k] for k in ("ema","candidate","oracle"))
        selected.append(dict(model=row["model"],batch=row["batch"],context=row["context"],steps=row["steps"],
                             pricing_source=row["source"],whole_ticks=full,fig7_normalized=normalized,
                             gain_vs_same_info_ema=1-new/full["same_info_ema"],
                             legal_max_speedup_vs_paise=full["paise"]/ideal,
                             legal_max_speedup_vs_ema=old/ideal,
                             remaining_gain_vs_legal_candidate_ms=(new-ideal)/TICKS_PER_MS,
                             legal_max_probe_ms_for_positive_gain=(old-ideal)/TICKS_PER_MS,
                             legal_max_probe_ms_for_five_pct=(95*old-100*ideal)/(100*TICKS_PER_MS)))
    return selected


def ordinary_and_negative():
    inputs=load("request-boundary/request-boundary.json")
    charge=inputs["candidate_stress_control_ns"]
    chosen=[]
    for r in records("cold-admission-matrix.csv"):
        if int(r["assumed_extra_pim_install_ns"])!=charge or int(r["batch"])>4:
            continue
        before=float(r["before_choice_ratio"])-1
        after=float(r["after_selection_ratio"])-1
        chosen.append(dict(model=r["model"],batch=int(r["batch"]),context=int(r["context"]),
                           steps=int(r["steps"]),guarded_decode_and_setup_loss=before,
                           forced_late_charge_loss=after,admission=r["cold_choice"]))
    if len(chosen)!=30 or max(r["guarded_decode_and_setup_loss"] for r in chosen)>.01:
        raise ValueError("The ordinary comparison is incomplete or exceeds the regression target")
    ordinary_shapes={(r["model"],r["batch"],r["context"]) for r in chosen}
    full=[r for r in inputs["request_replay_rows"] if shape(r)[:3] in ordinary_shapes]
    if len(full)!=len(chosen):
        raise ValueError("Ordinary decode rows did not align with their full-request boundary")
    if any(r["request_reduction"]<-.01 for r in full):
        raise ValueError("The whole-request ordinary comparison hit a regression")
    validated=[]
    for row in load("horizon-gate/complete-gpt-pairs.json")["results"]:
        if row["shape"].startswith("B16 C512 R64"):
            r=row["whole_request"]
            validated.append(dict(shape=row["shape"],unguarded_one_step_regression_pct=
                                  r["candidate_loss_pct_if_stops_after_one"],
                                  certified_minimum_steps_for_one_percent=r["minimum_certified_floor_to_activate"],
                                  certified_minimum_steps_for_five_percent=r["minimum_floor_guaranteeing_five_percent_in_trace"]))
    negatives=sorted((r for r in chosen if r["forced_late_charge_loss"]>.01),
                     key=lambda r:r["forced_late_charge_loss"],reverse=True)
    if not negatives or len(validated)!=2:
        raise ValueError("Expected retained real-data replay counterexamples")
    return dict(routine_cells=len(chosen),charged_startup_ns=charge,
                worst_ordinary_decode_plus_setup=max(r["guarded_decode_and_setup_loss"] for r in chosen),
                worst_ordinary_whole_request=max(-r["request_reduction"] for r in full),
                ordinary_holdout_replay=True,
                ordinary_regressions_without_precharging=negatives,forced_short_fixed_route=validated)


def main(destination):
    pairs=completed_pairs()
    replays=fair_replay()
    regular=ordinary_and_negative()
    companions=dict(llama_same_info_native=False,gpt_same_history_true_text_scoring=False)
    optional=[("llama_same_info_native","llama-c1024-r200-whole-av/repriced.json"),
              ("gpt_same_history_true_text_scoring","gpt-c512-r64-true-continuations/input-2/summary.json")]
    for label,path in optional:
        if (HERE/path).is_file():
            companions[label]=load(path)["status"]=="passed"
    ready=all(r["status"]=="passed" and r["improvement"]>=.05 for r in pairs)
    result=dict(status="passed" if ready else "pending",
                primary_two_models_two_pairs_at_least_five_pct=ready,
                baseline_and_candidate_full_pairs=pairs,
                whole_request_fig7_and_oracle_replay=replays,
                regular_and_negative_cases=regular,additional_controls=companions,
                scope="Separate full numeric evidence from sampled device timing, feasibility replay and hypotheses",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if destination is not None:
        destination.mkdir()
        with (destination/"cross-model-audit.json").open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
        with (destination/"matched-fig7.csv").open("x",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(("evidence","model","batch","context","steps","case","policy","request_ticks","over_paise"))
            for r in pairs:
                if r["status"]=="passed":
                    for policy,ticks in (("paise",r["paise_ticks"]),("ema",r["baseline_ticks"]),("candidate",r["candidate_ticks"])):
                        writer.writerow((r["evidence"],r["model"],r["batch"],r["context"],r["steps"],
                                         r["case"],policy,ticks,ticks/r["paise_ticks"]))
            for r in replays:
                for policy,ticks in r["whole_ticks"].items():
                    writer.writerow((r["pricing_source"],r["model"],r["batch"],r["context"],r["steps"],
                                     "heldout",policy,ticks,r["fig7_normalized"][policy]))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    args=ArgumentParser(description=__doc__)
    args.add_argument("--out",type=Path)
    main(args.parse_args().out)
