"""Measure same-history first-token differences in the second R64 input pair."""
import json
from pathlib import Path
from runpy import run_path

import numpy as np


HERE = Path(__file__).resolve().parent
R64 = HERE / "gpt-c512-r64"
INPUT = R64 / "input-2"
DIAGNOSTIC = run_path(str(HERE / "audit-gpt-c512-first-divergence.py"))
work = DIAGNOSTIC["work"]
read = DIAGNOSTIC["read"]
B, C = work["B"], work["C"]


def paired_traces():
    traces = []
    for arm in ("ema", "candidate"):
        rows = [json.loads(line) for line in (INPUT / f"{arm}-graph.jsonl").read_text().splitlines()]
        if len(rows) != 64 or any(row["suppressed_eos"] or row["step"] != i
                                  for i, row in enumerate(rows, start=1)):
            raise ValueError("Only the complete unsuppressed R64 input pair is qualified")
        traces.append(rows)
    return traces


def find_first(original, candidate):
    samples = {}
    for index in range(B):
        for step, (a,b) in enumerate(zip(original,candidate,strict=True)):
            if a["input"][index] != b["input"][index]:
                raise ValueError("The input diverged before its first output disagreement")
            if a["emitted"][index] != b["emitted"][index]:
                samples.setdefault(step,[]).append(index)
                break
    return samples


def main():
    sealed = read(R64 / "complete-pair-audit.json")
    if sealed["status"] != "passed" or sealed["natural_prompt_sets"] != 2:
        raise ValueError("The original R64 pair was not verified")
    original, candidate = paired_traces()
    samples = find_first(original, candidate)
    report = read(INPUT / "config.json")
    prompt = INPUT / "prompts.npy"
    digest = work["prefix"].full.digest
    prep = run_path(str(HERE / "run-gpt-long-request.py"))
    if prep["digest"](prompt) != report["prompts"]["token_file_sha256"]:
        raise ValueError("The numeric input digest changed")
    cfg = read(work["prefix"].full.BASELINE)
    weights = work["GPT2Weights"](work["ROOT"] / cfg["weights_dir"])
    spec = work["SPECS"]["gpt2_small"]
    model = work["Transformer"](spec, weights=weights)
    cache = work["KVCache"](spec,B,C+63)
    DIAGNOSTIC["warm_prefix"](model,cache,np.load(prompt,allow_pickle=False))
    prefix_sha256 = digest(cache.k[..., :C-1, :], cache.v[..., :C-1, :])
    if prefix_sha256 != report["prompt_kv_sha256"]:
        raise ValueError("The diagnostic prefill differs from the recorded R64 pair")
    training = work["read_profiles"](work["KNOWN"] / "native-gpt")[(spec.name, B, C)][512]
    profiles = tuple(training[k] for k in work["NAMES"])
    hardware = work["Hardware"](work["HARDWARE"])
    settings = cfg["atu_parameters"]

    def run_arm(name):
        return DIAGNOSTIC["evaluate"](model,cache,hardware,settings,profiles,original,samples,name)

    a = run_arm("gpu")
    cache.length = C-1
    cache.k[..., C-1:, :] = 0
    cache.v[..., C-1:, :] = 0
    b = run_arm("prefix")
    cases = []
    for step, indices in sorted(samples.items()):
        for i in indices:
            x, y = int(a[i].argmax()), int(b[i].argmax())
            if (x, y) != (original[step]["emitted"][i], candidate[step]["emitted"][i]) or x == y:
                raise ValueError(f"Recorded first disagreement was not reproduced at input {i} step {step+1}")
            cases.append(dict(index=i, step=step+1, ema_token=x, candidate_token=y,
                              **DIAGNOSTIC["scores"](a[i],b[i],x,y)))
    if len(cases) != B-read(INPUT/"comparison.json")["equal_sequences"]:
        raise ValueError("The diagnostic did not cover every divergent sequence")
    result = dict(status="passed", scope="GPT-2-small R64 independent input two, full numerical first disagreements",
                  diagnostic_has_no_latency_claim=True, prompt_kv_sha256=prefix_sha256, cases=cases)
    path = HERE / "gpt-r64-input2-first-divergence.json"
    with path.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
