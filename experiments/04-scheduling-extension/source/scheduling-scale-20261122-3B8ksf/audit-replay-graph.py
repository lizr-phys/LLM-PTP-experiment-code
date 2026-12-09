"""Recover the result from the completed full-graph replay and audit its ledger."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def audit(study):
    root=study/"gpt-full-prefix-replay"
    matched=read(study/"gpt-b16-full/inputs.json")
    base=read(study/"gpt-b16-full/paper-ema/result.json")
    sample=read(study/"frozen-kv-b16-c480.json")
    work=base["batch"]
    steps=base["output_steps"]
    layers=12
    rows=[json.loads(line) for line in (root/"checkpoint.jsonl").read_text().splitlines()]
    if [r["step"] for r in rows]!=list(range(steps)) or any(len(r["argmax"])!=work for r in rows):
        raise ValueError("Incomplete model outputs")
    if base["decode_input_sha256"]!=matched["decode_input_sha256"]:
        raise ValueError("The input to the reference changed")
    # The native reference records [request,token]. Replay checkpoints
    # record [token,request]. Match each request at the intended token.
    ref=list(zip(*base["argmax_sequences"],strict=True))
    if len(ref)!=steps or len(ref[0])!=work:
        raise ValueError("The reference outputs have a different shape")
    equal=sum(left==right for t,r in enumerate(rows) for left,right in zip(r["argmax"],ref[t],strict=True))
    cursor=0
    init=0
    intervals=Counter()
    executed=set()
    listed=set(("as.suffix","as.join","av.suffix","av.join"))
    with (root/"operators.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            before,after,ticks=(int(row[k]) for k in ("start_tick","end_tick","duration_ticks"))
            if before!=cursor or after-before!=ticks:
                raise ValueError("The raw execution ledger does not close")
            cursor=after
            if row["phase"]!="decode":
                if row["phase"]!="initialization":
                    raise ValueError("Unrecognized phase")
                init+=ticks
                continue
            t,l=int(row["token"]),int(row["layer"])
            label=row["name"]
            intervals[t]+=ticks
            if label.startswith(("kv.k.","kv.v.")):
                raise ValueError("An immutable mirror was updated")
            if label in listed or row["category"]=="pim_compute":
                event=(t,l,label)
                if event in executed:
                    raise ValueError("The decode graph repeated an attention path")
                executed.add(event)
    names=listed|{"attention_scores.profile","attention_values.profile"}
    expected={(j,l,name) for j in range(steps) for l in range(layers) for name in names}
    if executed!=expected or init!=sample["initialization_ticks"]*layers:
        raise ValueError("Incorrect per-layer paths or preparation")
    if any(r["ticks"]!=intervals[r["step"]] for r in rows):
        raise ValueError("The detailed timeline does not match the token log")
    with (root/"tokens.csv").open(newline="") as source:
        raw=[int(r["duration_ticks"]) for r in csv.DictReader(source)]
    device=sum(raw)
    if raw!=[r["ticks"] for r in rows] or cursor!=device+init:
        raise ValueError("The final total does not close")
    clock=base["tick_hz"]
    control_ns=sum(t["control_ns"] for t in rows)
    t_ema=base["simulated_ticks"]+base["initialization_ticks"]
    return {"status":"passed","scope":"Full pretrained model numerical execution; independently calibrated PIM service replay",
            "batch":work,"starting_context":base["context"],"layers":layers,"steps":steps,
            "total_output_tokens":steps*work,"matched_input_sha256":matched["decode_input_sha256"],
            "reference_argmax_matches":equal,
            "pim_score_replays":steps*layers,"pim_value_replays":steps*layers,
            "baseline_cold_ms":1e3*t_ema/clock,"candidate_decode_ms":1e3*device/clock,
            "candidate_init_ms":1e3*init/clock,"candidate_total_ms":1e3*(device+init)/clock,
            "candidate_python_token_plan_ns":control_ns,
            "warm_ratio":base["simulated_ticks"]/device,"cold_ratio":t_ema/(device+init),
            "cold_with_candidate_token_plan_ratio":t_ema/(device+init+control_ns*clock/1e9)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study",type=Path)
    args=ap.parse_args()
    print(json.dumps(audit(args.study),indent=2))


if __name__=="__main__":
    main()
