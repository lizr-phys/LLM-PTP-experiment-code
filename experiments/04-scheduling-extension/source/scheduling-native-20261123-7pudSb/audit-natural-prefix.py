"""Audit the same completed prefix of the two independent natural-text trial arms."""
import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
from statistics import fmean

TICK_HZ=1_200_000_000_000
HERE=Path(__file__).resolve().parent


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def mean_nll(data):
    return fmean(value for step in data for value in step["nll"])


def main(out):
    native=HERE/"gpt-text-pair"
    spec=json.loads((native/"run-config.json").read_text())
    old=rows(native/"manuscript-ema/steps.jsonl")
    new=rows(native/"compact-as/steps.jsonl")
    baseline=json.loads((native/"manuscript-ema/result.json").read_text())
    randomized=json.loads((HERE/"gpt-native/run-config.json").read_text())["inputs"]
    if (len(old)!=32 or not 0<len(new)<=len(old) or baseline["status"]!="passed" or
            spec["decode_sha256"]==randomized["decode_input_sha256"] or
            spec["checkpoint_sha256"]!=randomized["weights_sha256"]):
        raise ValueError("The two arms or independent text input did not match")
    manifest=HERE/"gpt-text/inputs.json"
    with manifest.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=spec["text_manifest_sha256"]:
            raise ValueError("The natural text input manifest differs")
    for group,checks in ((old,0),(new,12)):
        for j,r in enumerate(group):
            expected=(j,480+j,checks,16,16)
            actual=(r["step"],r["context"],r["checks"],len(r["argmax"]),len(r["nll"]))
            if actual!=expected or r["ticks"]!=sum(r["parts"].values()):
                raise ValueError("Different completed work or missing exclusive device intervals")
            if not all(math.isfinite(v) for v in r["nll"]):
                raise ValueError("Unusable output log probability")
    n=len(new)
    paired=old[:n]
    old_ticks=sum(r["ticks"] for r in paired)
    new_ticks=sum(r["ticks"] for r in new)
    count=sum(p==q for r,s in zip(paired,new,strict=True)
              for p,q in zip(r["argmax"],s["argmax"],strict=True))
    x,y=mean_nll(paired),mean_nll(new)
    report=dict(status="passed",scope="Same completed prefix of both fixed natural text arms, all 12 GPT-2 layers, steady decode only",
                source_inputs=spec,paired_steps=n,total_required_steps=32,outputs_per_arm=16*n,
                native_as_checks=12*n,argmax_matches=count,mean_nll_baseline=x,mean_nll_candidate=y,
                mean_nll_change=y-x,perplexity_ratio=math.exp(y-x),
                baseline_warm_ms=old_ticks*1e3/TICK_HZ,candidate_warm_ms=new_ticks*1e3/TICK_HZ,
                warm_speedup=old_ticks/new_ticks,warm_latency_cut=1-new_ticks/old_ticks,
                cold_candidate_receipt_exists=(native/"compact-as/result.json").exists())
    with out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k!="source_inputs"},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    main(p.parse_args().output)

