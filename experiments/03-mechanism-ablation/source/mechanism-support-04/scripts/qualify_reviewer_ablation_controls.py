#!/usr/bin/env python3
"""Check the model against actual native M1 execution and report sensitivities."""
import argparse
import csv
import json
from pathlib import Path
import sys

from analyze_reviewer_ablation import equal_arrays, read_csv, write_csv
from prepare_reviewer_ablation_profiles import ROOT, SOURCE_SUMMARY, read, sha


def native_anchor(study):
    with SOURCE_SUMMARY.open(encoding="utf-8-sig") as f:
        row = next(d for d in csv.DictReader(f) if d["condition"] == "S"
                   and d["batch"] == "8" and d["mode"] == "paise")
    native = Path(row["source_run"])
    modeled = study/"stress-01/cases/b8-static-dla"
    import numpy as np
    with np.load(native/"numerical.npz", allow_pickle=False) as x, \
            np.load(modeled/"numerical.npz", allow_pickle=False) as y:
        checks = {}
        for name in x.files:
            candidate = y[{"k":"key", "v":"value"}.get(name,name)]
            expected = x[name]
            if name in ("k","v"):
                candidate = candidate[..., :expected.shape[-2], :]
            if name in ("logits","hidden","tokens"):
                candidate = candidate[:4]
            checks[name] = expected.shape == candidate.shape and \
                expected.dtype == candidate.dtype and expected.tobytes() == candidate.tobytes()
        if not all(checks.values()):
            raise ValueError("Prior native full-model anchor is not numerically identical")
    native_time = float(row["decode_ms"])
    profiled_time = sum(int(x["duration_ticks"]) for x in read_csv(modeled/"tokens.csv")[:4])/1.2e9
    native_events = read_csv(native/"operators.csv")
    recorded = read_csv(modeled/"operators.csv")
    essential = {"as.kernel", "av.kernel", "as.readback", "av.readback",
                 "kv.k.write", "kv.v.rmw_read", "kv.v.write"}
    def event_bytes(events, modeled):
        old = {}
        for row in events:
            if row["phase"] != "decode" or int(row["token"]) >= 4 or row["name"] not in essential:
                continue
            key = (row["token"], row["layer"], row["name"])
            cols = ("read_bytes", "write_bytes", "input_upload_bytes")
            old[key] = tuple(int(row.get(c) or 0) for c in cols)
        return old
    if event_bytes(native_events, False) != event_bytes(recorded, True):
        raise ValueError("Native PIM reads/transfers differ from the replayed geometry")
    return dict(native_ms=native_time, modeled_ms=profiled_time,
                observed_relative_error=(profiled_time/native_time-1)*100,
                validation_scope="Same workload/geometry first 4 steps, aggregate closure and numerical anchor. "
                "The native trace supplied service phases, so this is a reconstruction check.",
                exact_numeric_arrays=checks, exact_pim_transfer_bytes=True,
                sources={str(p):sha(p) for p in (native/"numerical.npz",native/"operators.csv",
                           modeled/"numerical.npz",modeled/"operators.csv",SOURCE_SUMMARY)})


def history(study):
    directory = ROOT/"results/m3-layout-b8-20261024/analysis"
    summary = read(directory/"summary.json")
    means = read_csv(directory/"continuous-decode-means.csv")
    checks = read_csv(directory/"checkpoints.csv")
    if summary["status"] != "completed_authorized_two_layout_scope":
        raise ValueError("Historical static layouts are not qualified")
    result = []
    for batch in ("1","2","4","8"):
        default, reference = [next(x for x in means if x["batch"] == batch and x["layout"] == layout)
                              for layout in ("default","balanced")]
        a,b = [next(x for x in checks if x["batch"] == batch and x["layout"] == layout
                    and x["context"] == "512") for layout in ("default","balanced")]
        total = float(default["full_layer_step_ms"])
        new = float(reference["full_layer_step_ms"])
        result.append(dict(batch=int(batch), initial_context=512,
                           old_v_peak_mean=float(a["v_peak_mean"]),
                           reference_v_peak_mean=float(b["v_peak_mean"]),
                           old_v_active_banks=int(a["v_active_banks"]),
                           reference_v_active_banks=int(b["v_active_banks"]),
                           old_step_ms=total, reference_step_ms=new,
                           delta_percent=(new/total-1)*100,
                           source_scope="Historical static diagnostic replay. C migration is separate."))
    decision = ROOT/"results/r2c2-b16c512-decision-stop-20261107-v2/analysis"
    if read(decision/"validation.json")["status"] != "passed":
        raise ValueError("Historical B16 extension is not qualified")
    gains = next(x for x in read_csv(decision/"speedups.csv")
                 if x["comparison"] == "s7-online_over_s7-decision")
    data = dict(
        B16=dict(device_speedup=float(gains["device_formal"]),
                 serial_host_estimate=float(gains["serial_wall_value"]),
                 serial_complete_estimate=float(gains["full_serial_wall_value"]),
                 source_scope="Qualified fixed C512 single-layer B16 stress with -99% prior offset. "
                 "Two input seeds. Measured CPython controller cost only.",
                 comparison="original EMA / first-window initialization plus decision stopping"),
        C_historical_rows=result,
        sources={str(p):sha(p) for p in
                 (directory/"summary.json",directory/"continuous-decode-means.csv",
                  directory/"checkpoints.csv",decision/"validation.json",decision/"speedups.csv")},
    )
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    data = dict(status="passed", native_full_model_reconstruction=native_anchor(args.study),
                historical_controls=history(args.study))
    with args.output.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
    print(json.dumps({k:v for k,v in data["native_full_model_reconstruction"].items()
                      if k != "sources"}),flush=True)


if __name__ == "__main__":
    main()
