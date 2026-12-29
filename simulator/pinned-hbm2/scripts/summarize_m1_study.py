#!/usr/bin/env python3
"""Audit real three-mode results and export M1 tables; never fill missing cases."""
import argparse, csv, datetime, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_m1_suite import read, sha, metrics
from compare_m1 import compare
from compare_paise import clocks
CATEGORIES = ("dla", "kv_update", "gpu_compute", "pim_compute", "transfer", "sync")
BUCKETS = ("input", "output", "kv_index", "kv_merge", "other")

def write_csv(path, rows):
    if not rows:
        raise ValueError("No completed data to export")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def dla_bucket(name):
    if name.startswith(("kv.k.", "kv.v.")):
        return "kv_index" if name.endswith(".index") else "kv_merge" if name.endswith(".merge") else "other"
    return "input" if name.endswith(".input") else "output" if name.endswith(".output") else "other"

def pair_effect(rows):
    """Separate directly removed DLA time from real refresh/alignment changes."""
    modes = {r["mode"]: r for r in rows}
    g, p, i = (modes[k] for k in ("gpu_only", "paise", "ideal"))
    delta = p["decode_ticks"] - i["decode_ticks"]
    parts = {c: p[c + "_ticks"] - i[c + "_ticks"] for c in CATEGORIES}
    if sum(parts.values()) != delta:
        raise ValueError("PAISE-Ideal difference is not explained by exclusive components")
    return dict(model=p["model"], hardware=p["hardware"], input_length=p["input_length"],
        output_length=p["output_length"], batch=p["batch"], seed=p["seed"],
        data_kind=p["data_kind"], pim_kv_capacity=p["pim_kv_capacity"],
        numerical_policy=p.get("numerical_policy","strict_gpu"),
        gpu_strict_absolute_gate_passed=p.get("gpu_strict_absolute_gate_passed",True),
        gpu_only_ms=g["decode_ms"], paise_ms=p["decode_ms"], ideal_ms=i["decode_ms"],
        runtime_dla_ms=p["dla_ms"], runtime_dla_fraction=p["runtime_dla_fraction"],
        output_dla_ms=p.get("runtime_dla_output_ms",0),
        candidate_ingress_dla_ms=sum(p.get("runtime_dla_"+k+"_ms",0) for k in ("input","kv_index","kv_merge")),
        candidate_ingress_fraction=sum(p.get("runtime_dla_"+k+"_ms",0) for k in ("input","kv_index","kv_merge"))/max(1e-12,p["decode_ms"]),
        ideal_reduction_ms=delta / p["tick_hz"] * 1000,
        ideal_reduction_fraction=delta / max(1, p["decode_ticks"]),
        paise_vs_gpu_speedup=g["decode_ticks"] / max(1, p["decode_ticks"]),
        paise_vs_gpu_latency_change=p["decode_ticks"] / max(1, g["decode_ticks"]) - 1,
        **{c + "_delta_ms": v / p["tick_hz"] * 1000 for c, v in parts.items()})

def summarize_triplet(roots, label, pim_reference=None):
    checked = compare(roots,pim_reference)
    rows, token_rows, operators = [], [], []
    proof = {}
    for mode, directory in roots.items():
        result = read(directory / "result.json")
        row = metrics(directory)
        hz = result["timing"]["tick_hz"]
        row.update(case=label, numerical_policy=checked["numerical_policy"],
            gpu_strict_absolute_gate_passed=checked["gpu_strict_absolute_gate_passed"],
            data_kind=result["data_kind"],
            pim_kv_capacity=result["pim_kv_capacity"], tick_hz=hz,
            offload_policy=result["offload_policy"],
            initialized_total_ms=sum(c["duration_ticks"] for c in result["timing"]["components"]
                if c["phase"] == "initialization") / hz * 1000,
            prefill_ms=sum(c["duration_ticks"] for c in result["timing"]["components"]
                if c["phase"] == "prefill") / hz * 1000)
        for category in CATEGORIES:
            row[category + "_ms"] = row[category + "_ticks"] / hz * 1000
        row["initialization_dla_ms"] = row["initialization_dla_ticks"] / hz * 1000
        buckets = {k: 0 for k in BUCKETS}
        with (directory / "operators.csv").open() as f:
            for event in csv.DictReader(f):
                if event["category"] != "dla":
                    continue
                stage = dla_bucket(event["name"]) if event["phase"] == "decode" else "initialization"
                if event["phase"] == "decode":
                    buckets[stage] += int(event["duration_ticks"])
                detail = json.loads(event["gpu_trace_json"]) if event.get("gpu_trace_json") else {}
                operators.append(dict(case=label, model=row["model"], mode=mode,
                    hardware=row["hardware"], phase=event["phase"], token=event["token"],
                    layer=event["layer"], name=event["name"], stage=stage,
                    duration_ms=int(event["duration_ticks"]) / hz * 1000,
                    lane_read_bytes=int(event.get("read_bytes") or 0),
                    lane_write_bytes=int(event.get("write_bytes") or 0),
                    reference_hbm_read_bytes=int(detail.get("hbm_read_bytes", 0)),
                    reference_hbm_write_bytes=int(detail.get("hbm_write_bytes", 0)),
                    idealized=event.get("idealized", "")))
        if sum(buckets.values()) != row["dla_ticks"]:
            raise ValueError("DLA buckets do not sum to runtime DLA")
        for key, value in buckets.items():
            row["runtime_dla_" + key + "_ms"] = value / hz * 1000
        rows.append(row)
        for token in result["timing"]["tokens"]:
            token_rows.append(dict(case=label, model=row["model"], mode=mode, hardware=row["hardware"],
                token=token["token"], cache_length=row["input_length"] + token["token"],
                decode_ms=token["duration_ticks"] / hz * 1000,
                dla_ms=token["dla_ticks"] / hz * 1000))
        if mode != "gpu_only":
            proof[mode] = clocks(directory)
            if proof[mode]["backend_cycles"] != proof[mode]["gem5_cycles"]:
                raise ValueError("Backend and event-queue clocks differ")
    effect = pair_effect(rows)
    effect["case"] = label
    return rows, token_rows, operators, effect, dict(comparison=checked, clocks=proof)

def plot_figures(out, rows, effects):
    """Three compact working plots from exported actual measurements."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    labels = sorted({r["case"] for r in rows})
    colors = ["#e69f00", "#999999", "#0072b2", "#009e73", "#cc79a7", "#56b4e9"]
    def axes():
        fig, grid = plt.subplots(1, len(labels), figsize=(5.3 * len(labels), 4.4), squeeze=False)
        return fig, grid[0]
    def title(ax, r):
        ax.set_title(f'{r["model"]}: S={r["input_length"]}, N={r["output_length"]}, KV={r["pim_kv_capacity"]}\n{r["hardware"]}', fontsize=10)
        ax.set_ylabel("Simulated milliseconds")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    def save(fig, name, handles=None, legend_labels=None):
        if handles:
            fig.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .13 if handles else .02, 1, .94))
        for suffix in ("png", "pdf"):
            fig.savefig(out / (name + "." + suffix), dpi=160, bbox_inches="tight")
        plt.close(fig)
    fig, grid = axes()
    for ax, label in zip(grid, labels):
        local = {r["mode"]: r for r in rows if r["case"] == label}
        names = ["gpu_only", "paise", "ideal"]
        x = np.arange(3); bottom = np.zeros(3)
        bars = []
        for category, color in zip(CATEGORIES, colors):
            values = np.array([local[n][category + "_ms"] for n in names])
            bar = ax.bar(x, values, bottom=bottom, color=color, width=.65)
            bars.append(bar[0]); bottom += values
        ax.set_xticks(x, ["GPU-only", "PAISE", "Ideal"])
        for pos, value in zip(x, bottom):
            ax.annotate(f"{value:.3f}", (pos, value), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set_ylim(0, max(bottom) * 1.15)
        title(ax, local["paise"])
    fig.suptitle("Decode time by exclusive component", fontsize=12)
    save(fig, "decode-breakdown", bars, list(CATEGORIES))
    fig, grid = axes()
    for ax, label in zip(grid, labels):
        r = next(r for r in rows if r["case"] == label and r["mode"] == "paise")
        values = [r["runtime_dla_" + b + "_ms"] for b in BUCKETS]
        ax.bar(range(len(BUCKETS)), values, color=colors[:len(BUCKETS)])
        ax.set_xticks(range(len(BUCKETS)), ["Input", "Output", "KV index", "KV merge", "Other"], rotation=20)
        title(ax, r)
    fig.suptitle("PAISE runtime DLA components", fontsize=12)
    save(fig, "dla-breakdown")
    fig, grid = axes()
    for ax, label in zip(grid, labels):
        r = next(r for r in rows if r["case"] == label and r["mode"] == "paise")
        e = next(e for e in effects if e["case"] == label)
        values = [e["runtime_dla_ms"], e["ideal_reduction_ms"]]
        ax.bar([0, 1], values, color=[colors[0], colors[2]], width=.6)
        ax.axhline(0, color="black", linewidth=.6)
        ax.set_xticks([0, 1], ["Direct DLA time", "PAISE - Ideal"])
        for x, value in enumerate(values):
            ax.annotate(f"{value:.4f}", (x, value), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.margins(y=.25)
        title(ax, r)
    fig.suptitle("Direct DLA cost and end-to-end effect", fontsize=12)
    save(fig, "ideal-effect")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", type=Path)
    p.add_argument("--runs", type=Path, nargs=3, help="Historical audit: GPU-only, PAISE, Ideal, in that order")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--completed-only",action="store_true",
                   help="Export completed suites with an explicit partial status; never fill missing cases")
    a = p.parse_args()
    if bool(a.study_dir) == bool(a.runs):
        p.error("Choose --study-dir or --runs")
    out = (a.output_dir or (a.study_dir / ("partial-analysis" if a.completed_only else "analysis") if a.study_dir else None))
    if out is None:
        p.error("--runs requires --output-dir")
    out = (ROOT / out).resolve()
    if not out.is_relative_to(ROOT):
        p.error("Output stays inside PAISE")
    groups = []
    plan = None
    missing=[]
    if a.study_dir:
        study = (ROOT / a.study_dir).resolve()
        plan = read(study / "plan.json")
        for case in plan["cases"]:
            statefile=study / case["id"] / "suite-state.json"
            state=read(statefile) if statefile.exists() else {"status":"no_completed_suite_state"}
            if state["status"] != "passed":
                if a.completed_only:
                    missing.append(dict(case=case["id"],status=state["status"]))
                    continue
                p.error("Incomplete suite: " + case["id"])
            hardware = read(ROOT / case["hardware"])["name"]
            reference=state.get("numerical_references",{}).get(hardware)
            groups.append((case["id"], {m: ROOT / state["runs"][hardware][m]
                for m in ("gpu_only", "paise", "ideal")},ROOT/reference if reference else None))
    else:
        roots = {m: (ROOT / path).resolve()
                 for m, path in zip(("gpu_only", "paise", "ideal"), a.runs)}
        groups.append(("historical_audit", roots,None))
    out.mkdir(parents=True, exist_ok=True)
    state = dict(status="running", scope="completed_study_subset" if missing else "study" if plan else "historical_audit",
        missing_cases=missing,complete_study=bool(plan) and not missing,
        generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), checks={})
    allrows, tokens, ops, effects = [], [], [], []
    try:
        for label, roots, reference in groups:
            rows, token_rows, operators, effect, proof = summarize_triplet(roots, label,reference)
            if plan:
                cfg = plan["config"]
                case = next(c for c in plan["cases"] if c["id"] == label)
                for row in rows:
                    for arg in ("input_length", "output_length", "seed"):
                        if row[arg] != cfg[arg]:
                            raise ValueError("Result differs from requested plan: " + arg)
                    if row["batch"] != cfg["batch_size"] or row["pim_kv_capacity"] != case["pim_kv_capacity"]:
                        raise ValueError("Result batch/capacity differs from requested plan")
                    if row["data_kind"] != case["data_kind"]:
                        raise ValueError("Result data source differs from requested plan")
                # Assert the *executed* placement, not just the CLI policy name.
                for mode in ("paise", "ideal"):
                    actual = read(roots[mode] / "result.json")["plan"]["plan"]
                    wanted = json.loads(json.dumps(case["plan"]["plan"]))
                    if actual != wanted:
                        raise ValueError("Executed offload list differs from frozen plan")
            allrows.extend(rows); tokens.extend(token_rows); ops.extend(operators); effects.append(effect)
            state["checks"][label] = proof
        write_csv(out / "summary.csv", allrows)
        write_csv(out / "effects.csv", effects)
        (out / "effects.json").write_text(json.dumps(effects,indent=2,ensure_ascii=False)+"\n")
        write_csv(out / "tokens.csv", tokens)
        write_csv(out / "dla_operations.csv", ops)
        lines = ["# M1 simulation results", "",
            "Scope covers " + state["scope"] + " with full-model execution and fixed AS and AV offloading.",
            "The table reports simulated device time. Host wall time measures the simulator's execution.", "",
            "| Model | KV capacity | S / N | Weights | GPU (ms) | PAISE (ms) | Ideal (ms) | Runtime DLA (%) | Ideal reduction (%) |",
            "|---|---:|---|---|---:|---:|---:|---:|---:|"]
        for row in effects:
            lines.append("| {model} | {pim_kv_capacity} | {input_length} / {output_length} | {data_kind} | {gpu_only_ms:.6f} | {paise_ms:.6f} | {ideal_ms:.6f} | {f:.3f} | {g:.3f} |".format(
                **row, f=row["runtime_dla_fraction"] * 100, g=row["ideal_reduction_fraction"] * 100))
        lines += ["", "The primary decoding metric excludes initialization and prefill. See summary.csv for both.",
            "KV updates include layout adaptation and transfers. Count these costs once.",
            "The PAISE–Ideal gap includes changes in DRAM refresh and alignment. See *_delta_ms.",
            "Lane bytes, GPU HBM bytes and PIM link bytes measure different traffic.",
             "historical_audit covers earlier runs. Compare model effects only at matched KV capacity.",
            "Groups with outstanding checks include " + json.dumps(missing),
             "summary.csv and effects.csv record numerical checks and the original GPU absolute error threshold.",
            "candidate_ingress_* measures the cost of input processing, KV indexing and merging. Estimating ATU savings requires separate simulation."]
        (out / "README.md").write_text("\n".join(lines) + "\n")
        plot_figures(out, allrows, effects)
        state.update(status="partial" if missing else "passed", cases=len(groups),
            script_sha256=sha(Path(__file__)),
            artifacts={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != "analysis.json"})
    except (ValueError, KeyError, OSError, AssertionError) as error:
        state.update(status="failed", error=str(error))
    (out / "analysis.json").write_text(json.dumps(state, indent=2) + "\n")
    print("M1_ANALYSIS", out, state["status"], flush=True)
    return 0 if state["status"] in ("passed","partial") else 1

if __name__ == "__main__":
    raise SystemExit(main())
