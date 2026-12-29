#!/usr/bin/env python3
"""Read existing evidence only; never launch a simulation or change raw results."""
import argparse
import csv
import hashlib
import html
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paise.motivation import m1_measure

M1_FIELDS = [
    ("case", "Experiment ID", "One condition per row"),
    ("model", "Model", "All 12 layers of GPT-2-small"),
    ("mode", "Execution mode", "PAISE with fixed AS and AV offloading"),
    ("input_length", "Input tokens", "Context length at the start of decoding"),
    ("output_length", "Generated tokens", "Timing covers four decoding steps"),
    ("batch", "Batch size", "Number of concurrent sequences"),
    ("hardware", "Hardware configuration", "512 and 256 denote effective GPU bandwidth in GB/s"),
    ("offload_policy", "Offload policy", "as_av places attention scores and weighted sums on PIM"),
    ("pim_kv_capacity", "Reserved PIM KV capacity", "1024 tokens throughout this study, independent of valid length"),
    ("data_kind", "Data type", "Pretrained GPT-2 weights and seeded token IDs"),
    ("decode_ms", "Total PAISE decode time", "Milliseconds across all categories, excluding initialization and prefill"),
    ("broad_gpu_adaptation_ms", "Combined time for the three adaptation categories", "Milliseconds including required arithmetic in fused kernels"),
    ("broad_gpu_adaptation_fraction", "Fraction of PAISE time across the three categories", "Fraction from 0 to 1. Multiply by 100 for percent"),
    ("standalone_layout_ms", "Blue, standalone layout work", "Input packing and KV indexing in ms. Other layout work may occur in fused operations"),
    ("standalone_layout_fraction", "Blue fraction of PAISE time", "Fraction from 0 to 1 with PAISE as the denominator"),
    ("fused_output_ms", "Red, output reduction and layout", "Time in ms to combine PIM partial sums and arrange the output. Some arithmetic is essential"),
    ("fused_masked_update_ms", "Yellow, KV preservation and merged writeback", "Time in ms to preserve existing packed elements and merge new KV entries"),
    ("pure_layout_total_identifiable", "Can all pure layout costs be isolated?", "False indicates that costs overlap, independent of numerical correctness"),
    ("definition", "Accounting rule", "Fused arithmetic and layout are kept together"),
    ("source_run", "Original PAISE run directory", "Ubuntu run containing result.json and operators.csv"),
    ("result_sha256", "Result SHA-256", "Checks result.json for changes"),
    ("operators_sha256", "Operator log SHA-256", "Checks operators.csv for changes"),
]

def load(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_csv(path, header, data):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(data)

def table(header, data):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value)
    return '<div class="scroll"><table><thead><tr>' + ''.join(
        '<th>' + html.escape(str(x)) + '</th>' for x in header
    ) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(
        '<td>' + html.escape(cell(x)) + '</td>' for x in line
    ) + '</tr>' for line in data) + '</tbody></table></div>'

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    study, out = args.study_dir.resolve(), args.output_dir.resolve()
    if out.exists():
        raise SystemExit("Use a new output directory; existing records are preserved")
    index = load(study / "latest-analysis.json")
    analysis = Path(index["directory"])
    state = load(study / "study.json")
    raw_m1, raw_m3 = rows(analysis / "m1.csv"), rows(analysis / "m3.csv")
    out.mkdir(parents=True)
    raw_dir = out / "raw"
    raw_dir.mkdir()
    provenance = []
    def copy_source(path, name):
        dest = raw_dir / name
        shutil.copyfile(path, dest)
        assert digest(path) == digest(dest)
        provenance.append(dict(source=str(path), copy=str(dest.relative_to(out)), sha256=digest(path)))
    copy_source(analysis / "m1.csv", "m1.csv")
    copy_source(analysis / "m3.csv", "m3.csv")
    cases, all_tokens = [], []
    labels = {"gpt2-s128": "A baseline", "gpt2-s512": "B long input", "gpt2-half": "C half bandwidth"}
    for raw in raw_m1:
        key = raw["case"]
        entry = state["cases"][key]
        run, gpu = Path(entry["paise"]), Path(entry["gpu_only"])
        measured, tokens, events = m1_measure(run)
        for field in ("decode_ms", "broad_gpu_adaptation_ms", "broad_gpu_adaptation_fraction",
                      "standalone_layout_ms", "standalone_layout_fraction", "fused_output_ms", "fused_masked_update_ms"):
            assert math.isclose(measured[field], float(raw[field]), rel_tol=1e-12, abs_tol=1e-12), (key, field)
        assert digest(run / "result.json") == raw["result_sha256"]
        assert digest(run / "operators.csv") == raw["operators_sha256"]
        comparison = load(entry["comparison"])
        assert comparison["passed"] and comparison["pim_reference"]["passed"]
        assert comparison["checks"]["tokens"]["equal"]
        r, g = load(run / "result.json"), load(gpu / "result.json")
        assert r["timing"]["tick_hz"] == g["timing"]["tick_hz"]
        hz = r["timing"]["tick_hz"]
        gpu_ms = g["timing"]["simulated_ticks"] / hz * 1000
        for name, path in (("paise-result.json", run/"result.json"), ("gpu-result.json", gpu/"result.json"),
                           ("operators.csv", run/"operators.csv"), ("comparison.json", Path(entry["comparison"]))):
            copy_source(path, key + "-" + name)
        cases.append(dict(key=key, label=labels[key], raw=raw,
            gpu_ms=gpu_ms, paise_ms=measured["decode_ms"],
            gpu_ticks=g["timing"]["simulated_ticks"], paise_ticks=r["timing"]["simulated_ticks"], tick_hz=hz,
            bandwidth=r["hardware"]["gpu"]["memory_bandwidth_GBs"], correctness="Passed independent FP16 and GPU token checks",
            standalone_ms=measured["standalone_layout_ms"], output_ms=measured["fused_output_ms"],
            masked_ms=measured["fused_masked_update_ms"], broad_ms=measured["broad_gpu_adaptation_ms"],
            other_ms=measured["decode_ms"]-measured["broad_gpu_adaptation_ms"],
            source_gpu=str(gpu), source_paise=str(run)))
        all_tokens.extend(dict(case=key, **row) for row in tokens)
    assert len(cases) == 3
    m3 = []
    for raw in raw_m3:
        assert raw["independent_fp16_bitwise_passed"] == raw["layouts_bitwise_equal"] == "True"
        hz = float(raw["tick_hz"])
        line = dict(raw=raw, context=int(raw["context_length"]),
            phase="Continuous decoding" if raw["continuous_decode_member"] == "True" else "Prefill prefix checkpoint",
            default_pim_ms=int(raw["static_pim_service_ticks"])/hz*1000,
            reference_pim_ms=int(raw["balanced_pim_service_ticks"])/hz*1000,
            default_token_ms=int(raw["static_trace_token_ticks"])/hz*1000,
            reference_token_ms=int(raw["balanced_trace_token_ticks"])/hz*1000)
        line["pim_difference_pct"] = float(raw["slowdown"])*100
        line["token_difference_pct"] = float(raw["trace_token_slowdown"])*100
        assert math.isclose(line["pim_difference_pct"], (line["default_pim_ms"]/line["reference_pim_ms"]-1)*100, abs_tol=1e-10)
        m3.append(line)
    headers = ["Experiment", "Input tokens", "GPU bandwidth (GB/s)", "GPU-only total (ms)", "Fixed AS+AV total (ms)", "Extra PAISE time (ms)", "Slowdown vs GPU-only (%)"]
    totals = [[c["label"], int(c["raw"]["input_length"]), c["bandwidth"], c["gpu_ms"], c["paise_ms"],
               c["paise_ms"]-c["gpu_ms"], (c["paise_ms"]/c["gpu_ms"]-1)*100] for c in cases]
    colors_header = ["Experiment", "Blue (ms)", "Red (ms)", "Yellow (ms)", "Three categories (ms)", "Other work (ms)", "PAISE total (ms)", "Three categories / PAISE (%)"]
    colors = [[c["label"], c["standalone_ms"], c["output_ms"], c["masked_ms"], c["broad_ms"],
               c["other_ms"], c["paise_ms"], c["broad_ms"]/c["paise_ms"]*100] for c in cases]
    m3_header = ["Existing KV length", "Source", "Default PIM service (ms)", "Distributed PIM service (ms)", "Default vs reference (%)", "Default all-layer token (ms)", "Reference all-layer token (ms)", "All-layer difference (%)"]
    m3_values = [[m["context"],m["phase"],m["default_pim_ms"],m["reference_pim_ms"],m["pim_difference_pct"],m["default_token_ms"],m["reference_token_ms"],m["token_difference_pct"]] for m in m3]
    bank_header = ["Existing KV length", "Default K peak/mean", "Reference K peak/mean", "Default V peak/mean", "Reference V peak/mean"]
    banks = [[m["context"]]+[float(m["raw"][k]) for k in ("static_k_imbalance","balanced_k_imbalance","static_v_imbalance","balanced_v_imbalance")] for m in m3]
    save_csv(out/"M1-total-time.csv", headers, totals)
    save_csv(out/"M1-layout-categories.csv", colors_header, colors)
    save_csv(out/"M1-field-guide.csv", ["Original column","Meaning","Units and interpretation"], M1_FIELDS)
    save_csv(out/"M1-per-token.csv", ["Experiment ID","Decode token index","Source token ID","Existing KV length","Total time (ms)","Input layout (ms)","KV indexing (ms)","Output reduction and layout (ms)","KV merge (ms)","Three categories / PAISE (%)"],
        [[t["case"],t["token"]+1,t["token"],t["context_length"],t["total_ms"],t["input_layout_ms"],t["kv_index_layout_ms"],t["fused_output_reduction_layout_ms"],t["fused_masked_update_ms"],t["broad_gpu_adaptation_fraction"]*100] for t in all_tokens])
    save_csv(out/"M3-timing.csv", m3_header, m3_values)
    save_csv(out/"M3-bank-distribution.csv", bank_header, banks)
    payload = dict(source_analysis=str(analysis), source_head=None, cases=cases, tokens=all_tokens,
                   raw_m1=raw_m1, raw_m3=raw_m3, m1_dictionary=M1_FIELDS, m3=m3, provenance=provenance)
    import subprocess
    payload["source_head"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    (out/"source-data.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    blocks = ["<h1>M1 and M3 measurements</h1><p>Times come from completed simulations. Each M1 row covers four generated tokens across 12 layers at batch 1, seed 7 and KV capacity 1024. The main table excludes initialization and prefill.</p>",
        "<h2>1. Time to complete the same work</h2>"+table(headers,totals),
        "<p>The last column gives 100 × (fixed AS+AV time − GPU-only time) / GPU-only time. A positive value means fixed PAISE offload was slower. The experiment fixes operator placement.</p>",
        "<h2>2. Shares of PAISE time</h2>"+table(colors_header,colors),
        '<p><b class="blue">Blue</b> includes input packing and KV indexing. <b class="red">Red</b> combines PIM partial sums and prepares GPU output. <b class="yellow">Yellow</b> preserves packed elements and merges new KV entries.</p>',
        "<p>Blue covers standalone layout work. Red and yellow also contain required arithmetic and updates. Their combined time measures adaptation-related kernels. The remaining work completes the time breakdown.</p>",
        "<h2>3. Why fixed offloading takes longer here</h2><p>With a small batch and short output, the kernel still scans all 1024 reserved positions. The added PIM, transfer, synchronization and GPU layout costs exceed the GPU attention time saved. The static scheduler selects the GPU for these three cases. The hardware model, capacity and timing differ from the paper, so this comparison applies to the simulated configuration.</p>",
        "<h2>4. M3 bank imbalance and latency</h2><p>A high peak-to-mean ratio indicates an uneven distribution. To test its effect on latency, both layouts use identical inputs, capacity and kernel geometry. The reference distributes valid rows and tiles across banks and includes the extra indexing cost.</p>"+table(bank_header,banks)+table(m3_header,m3_values),
        "<p>The percentage difference is 100 × (default − reference) / reference. Positive values indicate a slower default. PIM service includes execution, transfers and synchronization. The all-layer token time also includes GPU operators and adaptation. Lengths 32 through 256 are prefill snapshots. Lengths 512 through 515 are consecutive decoding steps.</p><p>The default never exceeded the 5% slowdown threshold for three consecutive checkpoints. At 256, PIM service was 5.97% slower and all-layer time was 1.44% faster. The K peak-to-mean ratio fell as valid length grew. Scanning the full reservation can decouple storage imbalance from work per bank.</p>",
        "<h2>5. Field definitions</h2>"+table(["Original M1 column","Meaning","Units and interpretation"], M1_FIELDS),
        "<details><summary>Original M1 records (scroll horizontally)</summary>"+table(list(raw_m1[0]),[list(r.values()) for r in raw_m1])+"</details>",
        "<details><summary>Original M3 records (scroll horizontally)</summary>"+table(list(raw_m3[0]),[list(r.values()) for r in raw_m3])+"</details>",
        '<h2>6. Sources</h2><p>raw/ contains original tables, operator logs and paired results. source-data.json records the extracted values and SHA-256 checksums. The Llama PAISE run timed out and has no complete result. The tables omit that run. These observations describe the local simulation configuration.</p>'
        +table(["Original file","Archived copy","SHA256"],[[p["source"],p["copy"],p["sha256"]] for p in provenance])]
    style = "body{font:17px/1.65 Arial,sans-serif;max-width:1280px;margin:32px auto;padding:0 24px;color:#1d2939}h1{font-size:28px}h2{font-size:22px;margin-top:38px}table{border-collapse:collapse;width:100%;font-size:15px}th{background:#234061;color:white;text-align:left}td,th{padding:11px 12px;border-bottom:1px solid #dce2e8;vertical-align:top;white-space:nowrap}tbody tr:nth-child(even){background:#f5f7fa}.scroll{overflow:auto;margin:16px 0}.blue{color:#287bb5}.red{color:#bd3b3b}.yellow{color:#8c6300}details{margin:18px 0}summary{cursor:pointer}p{max-width:1100px}"
    (out/"index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>M1 and M3 measurements</title><style>'+style+'</style>'+''.join(blocks)+'</html>',encoding="utf-8")
    (out/"verification.json").write_text(json.dumps(dict(status="passed",m1_cases=len(cases),m1_decode_tokens=len(all_tokens),m3_checkpoints=len(m3),source_hashes_verified=True,exclusive_decode_ledger_verified=True,numerical_comparisons_verified=True,new_simulations=0),ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(dict(output=str(out),m1_cases=len(cases),m3_points=len(m3),status="passed",new_simulations=0),ensure_ascii=False))

if __name__ == "__main__":
    main()
