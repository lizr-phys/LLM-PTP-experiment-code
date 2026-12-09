"""Tie replayed step budgets to full-layer raw native receipts for the same GPT workload."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json
from hashlib import sha256

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/"scheduling-scale-20261122-3B8ksf"
NATIVE=HERE/"gpt-native"
REPLAY=ARCHIVE/"gpt-full-prefix-once"
TICKS=1_200_000_000_000


def json_read(p):
    return json.loads(p.read_text())


def json_lines(p):
    # A live native writer can leave a partial final line until its next fsync.
    return [json.loads(line) for line in p.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def raw_ticks(path):
    with path.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=32 or [int(r["token"]) for r in rows]!=list(range(32)):
        raise ValueError("Incomplete full reference decoder workload")
    return [int(r["duration_ticks"]) for r in rows]


def groups(path):
    result=defaultdict(Counter)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["phase"]!="decode":
                continue
            ticks=int(row["duration_ticks"])
            group=row["category"]
            result[int(row["token"])][group]+=ticks
    return dict(result)


def signed_range(values):
    return [min(values),max(values)]


def main(path):
    if path.exists():
        raise FileExistsError(path)
    current=json_read(NATIVE/"run-config.json")
    ref=Path(current["reference"])
    with ref.open("rb") as stream:
        import hashlib
        if hashlib.file_digest(stream,"sha256").hexdigest()!=current["reference_sha256"]:
            raise ValueError("The currently running job is not paired with this reference")
    baseline=json_read(ref)
    ref_input=json_read(ref.parent.parent/"inputs.json")
    if baseline["tick_hz"]!=TICKS or current["inputs"]!=ref_input:
        raise ValueError("The archived inputs or hardware clock do not match")

    live=json_lines(NATIVE/"steps.jsonl")
    archived=json_lines(REPLAY/"checkpoint.jsonl")
    arch_cost=raw_ticks(REPLAY/"tokens.csv")
    old_cost=raw_ticks(ref.parent/"tokens.csv")
    if not live or len(archived)!=32 or len(live)>32 or sum(old_cost)!=baseline["simulated_ticks"]:
        raise ValueError("One of the step ledgers is incomplete or inconsistent")
    arch_components=groups(REPLAY/"operators.csv")
    pairs,per_component=[],defaultdict(Counter)
    for j,real in enumerate(live):
        past=archived[j]
        if (real["step"],real["context"],real["decoded_tokens"],
                real["verified_native_queries"],real["model_calls"])!=(j,480+j,16,24,172):
            raise ValueError("Wrong full-model shape or partial work")
        if real["output_hash"]!=past["logits_sha256"] or real["argmax"]!=past["argmax"]:
            raise ValueError(f"Replayed and native numerical results differ for step {j}")
        if (sum(real["components"].values())!=real["ticks"] or
            sum(arch_components[j].values())!=arch_cost[j] or arch_cost[j]!=past["ticks"]):
            raise ValueError("Missing or double-counted exclusive device intervals")
        n_ticks,r_ticks=real["ticks"],past["ticks"]
        pairs.append(dict(step=j,context=real["context"],native_ticks=n_ticks,replay_ticks=r_ticks,
                          error_replay_over_native=r_ticks/n_ticks-1,output_sha256=real["output_hash"]))
        for key in real["components"]|arch_components[j]:
            per_component[key]["native"]+=real["components"].get(key,0)
            per_component[key]["replay"]+=arch_components[j].get(key,0)

    # The extrapolated part uses the archived growing-tail replay. Expose that
    # assumption separately rather than extending the measured prefix.
    init=json_read(NATIVE/"initialization.json")
    if sum(init["categories"].values())!=init["native_ticks"]:
        raise ValueError("Native preparation cost ledger does not close")
    extra=init["native_ticks"]+round(init["host_admission_ns"]*TICKS/1e9)
    baseline_preparation=baseline["initialization_ticks"]
    sensitivity=[]
    n=len(live)
    for multiplier in (0.99,1.0,1.01,1.03,1.05):
        costs=[x["ticks"] for x in live]+[round(value*multiplier) for value in arch_cost[n:]]
        progress=[]
        old,new=baseline_preparation,extra
        for step,(a,b) in enumerate(zip(old_cost,costs,strict=True),1):
            old+=a
            new+=b
            progress.append((step,1-new/old))
        sensitivity.append(dict(multiplier_for_unmeasured_replay_tail=multiplier,
                                first_break_even=next((k for k,u in progress if u>=0),None),
                                first_5pct=next((k for k,u in progress if u>=.05),None),
                                ratio_at_r32=progress[-1][1]))
    raw_gain=sum(old_cost[:n])-sum(x["ticks"] for x in live)
    report=dict(status="passed",scope="Complete GPT-2 B16 C480 replay compared with the durable beginning of its full native trial",
                direct_native_steps=n,independent_numeric_positions_matched=16*n,
                bitwise_hash_verified=True,retained_native_pim_query_checks=24*n,
                relative_replay_error_range=signed_range([x["error_replay_over_native"] for x in pairs]),
                paired_steps=pairs,matched_device_components={key:dict(x) for key,x in per_component.items()},
                initial_native_setup_ms=init["native_ticks"]*1e3/TICKS,
                measured_prepared_control_ms=init["host_admission_ns"]/1e6,
                raw_prefix_device_savings_ms=raw_gain*1e3/TICKS,
                directly_measured_prefix_including_cold_latency_cut=1-(
                    extra+sum(x["ticks"] for x in live))/(baseline_preparation+sum(old_cost[:n])),
                completion_projection_scope="Native measured prefix plus the archived replay tail, one-time original setup/control",
                completion_sensitivity=sensitivity,
                source_prefix_sha256=sha256(json.dumps(live,sort_keys=True).encode()).hexdigest())
    with path.open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print(f"matched {n} complete native steps, {24*n} cumulative PIM results")
    print(json.dumps({k:report[k] for k in ("relative_replay_error_range",
         "initial_native_setup_ms","measured_prepared_control_ms","completion_sensitivity")},indent=2))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args().output)

