"""Prove cached routing leaves the complete device/numerical execution unchanged."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def checkpoint(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--run",default="gpt-full-prefix-prepared")
    parser.add_argument("--constant-required",action="store_true")
    args=parser.parse_args()
    s=args.study
    d=s/args.run
    old=s/"gpt-full-prefix-replay"
    out=read(d/"result.json")
    a=read(s/"gpt-full-prefix-replay.audit.json")
    native=read(s/"gpt-b16-full.audit.json")
    compile_check=read(s/"prepared-dispatch.audit.json")
    if (s/(args.run+".exit")).read_text().strip()!="0" or not out["prepared_plan"]:
        raise ValueError("The prepared graph did not complete")
    if tuple(x["status"] for x in (a,native,compile_check))!=("passed",)*3:
        raise ValueError("Missing verification of the models or cached layer choices")
    if out["inputs_sha256"]!=a["matched_input_sha256"] or out["output_tokens"]!=a["total_output_tokens"]:
        raise ValueError("Prepared replay changed the work")
    same={}
    for name in ("tokens.csv","operators.csv"):
        sig=fingerprint(d/name)
        if sig!=fingerprint(old/name):
            raise ValueError(f"Cached output changed the simulated book for {name}")
        same[name]=sig
    raw=checkpoint(d/"checkpoint.jsonl")
    once=checkpoint(old/"checkpoint.jsonl")
    for basis,changed in zip(once,raw,strict=True):
        if {k:v for k,v in basis.items() if k!="control_ns"}!={
                k:v for k,v in changed.items() if k!="control_ns"}:
            raise ValueError("Cached dispatch changed a decoder output")
    new_plan=sum(t["control_ns"] for t in raw)
    before=sum(t["control_ns"] for t in once)
    second=1_200_000_000_000
    precomp=out["host_admission_ns"]
    if out["recorded_token_plan_ns"]!=new_plan:
        raise ValueError("Control total is inconsistent")
    if args.constant_required and (not out["constant_plan"] or new_plan!=0):
        raise ValueError("The constant route used extra per-token scheduling")
    baseline_ms=out["original_graph_ticks"]/second*1000
    total_ms=(out["candidate_device_ticks"]+out["candidate_setup_ticks"])/second*1000
    controlled=total_ms+(precomp+new_plan)/1e6
    print(json.dumps(dict(status="passed",scope=out["scope"],output_tokens=out["output_tokens"],
                          old_per_token_control_ns=before,prepared_per_token_control_ns=new_plan,
                          prepared_table_load_and_install_ns=precomp,unchanged_device_ledger_sha256=same,
                          baseline_ms=baseline_ms,candidate_ms=total_ms,
                          candidate_with_measured_control_ms=controlled,ratio_with_measured_control=
                          baseline_ms/controlled,matched_argmax_count=out["argmax_matching"],
                          same_logits_for_cached_and_uncached=True),indent=2))


if __name__=="__main__":
    main()
