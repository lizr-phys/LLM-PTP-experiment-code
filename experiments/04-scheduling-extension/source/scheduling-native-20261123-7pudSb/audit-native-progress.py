"""Summarize durable native work without treating a partial run as a result."""
import csv
from datetime import datetime
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent
BEFORE=HERE.parent/"scheduling-scale-20261122-3B8ksf"


def read(p):
    return json.loads(p.read_text())


def active_pid(stem, expected):
    pid_file=HERE/f"{stem}.pid"
    if not pid_file.exists():
        return None
    pid=int(pid_file.read_text())
    process=Path(f"/proc/{pid}/cmdline")
    try:
        command=process.read_bytes().replace(b"\0",b" ").decode()
    except FileNotFoundError:
        return None
    return pid if expected in command else None


def gpt_progress():
    expected=[("gpt-native", "run-gpt-native.py"), ("gpt-text-concurrent", "gpt-text-concurrent.sh")]
    raw=HERE/"gpt-native/steps.jsonl"
    steps=[]
    if raw.exists():
        for line in raw.read_text().splitlines():
            # The active writer fsyncs each completed row. An incomplete last row has no result.
            if line.endswith("}"):
                steps.append(json.loads(line))
    with (BEFORE/"gpt-b16-full/paper-ema/tokens.csv").open(newline="") as fp:
        baseline=list(csv.DictReader(fp))
    if len(steps)>32 or len(baseline)!=32:
        raise ValueError("Unexpected GPT-2 output count")
    for index,s in enumerate(steps):
        if (s["step"],s["context"],s["verified_native_queries"],s["decoded_tokens"])!=(index,480+index,24,16):
            raise ValueError("Wrong all-layer step receipt")
        if s["ticks"]!=sum(s["components"].values()):
            raise ValueError("Unclosed timing receipt")
    native=sum(s["ticks"] for s in steps)
    original=sum(int(item["duration_ticks"]) for item in baseline[:len(steps)])
    report=dict(completed_steps=len(steps), total_steps=32,
                native_verified_queries=24*len(steps), output_tasks=16*len(steps),
                live_workers={name:active_pid(name,process) for name,process in expected})
    if steps:
        report.update(warm_partial_baseline_ticks=original,warm_partial_candidate_ticks=native,
                      warm_partial_baseline_over_candidate=original/native)
    if (HERE/"gpt-native/initialization.json").exists():
        report["initialization"]=read(HERE/"gpt-native/initialization.json")
    for name,path in (("verified_result","gpt-native/result.json"),("text_result","gpt-text-pair/comparison.json")):
        if (HERE/path).exists():
            receipt=read(HERE/path)
            if receipt["status"]!="passed":
                raise ValueError(path)
            report[name]=receipt
    return report


def llama_progress():
    layers={}
    results={}
    balanced=run_path(str(HERE/"audit-llama-native.py"))["audit"]
    names=("llama-smoke","llama-all32-pair-a","llama-all32-pair-b")
    for run in names:
        layer=list((HERE/run).glob("layer-*.json"))
        layers[run]=len(layer)
        exit_file=HERE/f"{run}.exit"
        if exit_file.is_file() and exit_file.read_text().strip()=="0":
            results[run]=balanced(HERE/run)
    return dict(completed_layers_by_run=layers,verified_results=results,
                all_layer_worker=active_pid("llama-queue","llama-queue.sh"),
                capacity_holdout_worker=active_pid("llama-capacity-holdout","llama-capacity-holdout.sh"),
                fixed_input_traversal_checks=read(HERE/"order-check.json"),
                prepared_plan=read(HERE/"llama-full-plan-check.json"))


def main():
    small=read(HERE/"llama-compact-prefix-audit.json")
    compared=small["forecast_32_layers"][0]
    previous=read(BEFORE/"llama-prefix-audit.json")["results"][0]
    tuned_whole=previous["candidate_cold_ms"]*previous["ratio_vs_tuned_whole_with_setup"]
    ratio=tuned_whole/compared["new_prefix_total_ms"]
    result=dict(snapshot=datetime.now().astimezone().isoformat(), gpt_2=gpt_progress(),
                llama_2=llama_progress(),
                llama32_same_info_projection=dict(tuned_whole_ms=tuned_whole,
                   compact_dual_prefix_ms=compared["new_prefix_total_ms"],
                   ratio_vs_tuned_whole=ratio, relative_latency_reduction=1-1/ratio))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

