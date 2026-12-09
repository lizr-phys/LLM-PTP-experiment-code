"""Reconcile two complete GPT-2 R64 decoder traces with request pricing."""
from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "gpt-c512-r64"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def phases(file, batch, context, horizon):
    with file.open() as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == horizon and batch > 0
    total = 0
    previous = None
    outputs = []
    masks = 0
    for step, row in enumerate(rows):
        assert row["step"] == step + 1 and row["context"] == context + step
        assert len(row["input"]) == len(row["emitted"]) == batch
        assert previous is None or row["input"] == previous
        assert all(0 <= x < 50257 for x in row["input"] + row["emitted"])
        assert set(row["phases_ticks"]) == {"gpu_compute","kv_update"}
        assert all(v > 0 for v in row["phases_ticks"].values())
        previous = row["emitted"]
        outputs.append(previous)
        total += sum(row["phases_ticks"].values())
        masks += row["suppressed_eos"]
    return total, rows[0]["input"], outputs, masks


def verify(case, pricing):
    directory = WORK / f"input-{case+1}"
    result = read(directory/"comparison.json")
    config = read(directory/"config.json")
    b,c,r,layers = [result[k] for k in ("batch","context","steps","layers")]
    assert result["status"] == "passed" and (b,c,r,layers) == (16,512,64,12)
    assert result["model"] == "gpt2_small" and result["output_positions_per_arm"] == b*r
    gpu, input_a, a, masked_a = phases(directory/"ema-graph.jsonl",b,c,r)
    our_gpu, input_b, z, masked_z = phases(directory/"candidate-graph.jsonl",b,c,r)
    assert input_a == input_b
    assert result["eos_suppression"] == {"ema":masked_a,"prefix":masked_z}
    equal = sum(x==y for i,j in zip(a,z,strict=True) for x,y in zip(i,j,strict=True))
    same_sequences = sum(i==j for i,j in zip(zip(*a,strict=True),zip(*z,strict=True),strict=True))
    assert result["equal_positions"] == equal and result["equal_sequences"] == same_sequences
    assert result["gpt_fp16_packed_queries"] == 2*layers*r
    assert gpu == result["original_decode_ticks"] and our_gpu == result["candidate_gpu_ticks"]
    common = sum(result["prompt_ticks"].values())
    assert common == pricing["common_prompt_ticks"]
    extras = sum(result[k] for k in ("candidate_native_setup_ticks","candidate_native_replay_ticks",
                                     "candidate_control_tick_sensitivity"))
    assert result["candidate_native_setup_ticks"] == pricing["candidate_layout_ticks"]
    assert result["candidate_native_replay_ticks"] == pricing["candidate_native_ticks"]
    assert result["candidate_control_tick_sensitivity"] == pricing["candidate_stress_control_ticks"]
    assert result["original_request_ticks"] == gpu+common
    assert result["candidate_request_ticks"] == our_gpu+extras+common
    assert result["request_reduction"] == 1-result["candidate_request_ticks"]/result["original_request_ticks"]
    assert result["original_request_ticks"] == pricing["original_request_ticks"]
    assert config["native_profiles"] == pricing["native_witnesses"]
    assert all(digest(WORK / x["path"]) == x["sha256"] for x in config["native_profiles"])
    input_file = HERE/"gpt-text/fixed-inputs.npy" if case == 0 else directory/"prompts.npy"
    assert digest(input_file) == config["prompts"]["token_file_sha256"]
    return result, config


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.case is not None:
        exit_path = WORK/f"case-{args.case}.exit"
        if exit_path.read_text().strip() != "0":
            raise RuntimeError(f"Numerical case {args.case} did not finish successfully")
        price = read(WORK/"endpoint-priced-request.json")
        result, config = verify(args.case, price)
        print(json.dumps(dict(status="passed", case=args.case, layers=result["layers"],
                              output_positions_per_arm=result["output_positions_per_arm"],
                              request_reduction=result["request_reduction"],
                              input_sha256=config["prompts"]["token_file_sha256"],
                              equal_sequences=result["equal_sequences"],
                              eos_suppression=result["eos_suppression"],
                              exact_pricing_ticks=(result["candidate_request_ticks"]==price["candidate_request_ticks"])),
                         indent=2))
        return
    code = WORK.with_suffix(".exit")
    if not code.exists():
        counts = []
        for i in range(2):
            folder = WORK/f"input-{i+1}"
            records = {}
            for key in ("ema-graph", "candidate-graph"):
                p = folder/f"{key}.jsonl"
                if p.is_file():
                    records[key] = sum(line.endswith("\n") for line in p.read_text().splitlines(keepends=True))
            counts.append(records)
        print(json.dumps(dict(status="in_progress_or_waiting",completed_graph_steps=counts),indent=2))
        return
    if code.read_text().strip() != "0":
        raise RuntimeError(f"Long request wrapper failed with {code.read_text().strip()}")
    pricing = read(WORK/"endpoint-priced-request.json")
    assert pricing["status"] == "passed" and pricing["native_queries"] == 12
    pairs = [verify(i,pricing) for i in range(2)]
    assert len({c["prompts"]["token_file_sha256"] for _,c in pairs}) == 2
    old, new = [c["prompts"]["book_sources"] for _,c in pairs]
    for a,b in zip(old,new,strict=True):
        assert a["book"]==b["book"] and a["sha256"]==b["sha256"]
        assert all(x1<=y0 or y1<=x0 for x0,x1 in a["windows"] for y0,y1 in b["windows"])
    reductions = [r["request_reduction"] for r,_ in pairs]
    report = dict(status="passed",scope="Both matched GPT-2 numerical graphs with native sampled PIM timings",
                  natural_prompt_sets=2,outputs_per_arm=1024,layers=12,request_reductions=reductions,
                  both_at_least_five_pct=min(reductions)>=.05,
                  request_estimate_deltas_ticks=[r["candidate_request_ticks"]-pricing["candidate_request_ticks"]
                                                 for r,_ in pairs])
    output = WORK/"complete-pair-audit.json"
    if output.is_file():
        assert read(output)==report
    else:
        with output.open("x") as f:
            json.dump(report,f,indent=2)
            f.write("\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

