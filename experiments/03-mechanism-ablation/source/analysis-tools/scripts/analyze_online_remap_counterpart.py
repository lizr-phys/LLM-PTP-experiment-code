#!/usr/bin/env python3
"""Audit the physical Active/Shadow counterpart to the manuscript's Fig. 9."""

import argparse
import csv
from pathlib import Path

import numpy as np

from run_active_paise import read_json, sha, write_json


def read_rows(path):
    with path.open(newline="") as stream:
        return [{key:int(value) for key,value in row.items()} for row in csv.DictReader(stream)]


def metrics(rows, hz):
    us=1e6/hz
    elapsed=np.array([r["duration_ticks"] for r in rows],dtype=np.int64)
    mean=float(elapsed.mean())*us
    return dict(steps=len(rows),total_ms=int(elapsed.sum())/hz*1000,mean_us=mean,
                p95_us=float(np.quantile(elapsed,.95,method="higher"))*us,
                p99_us=float(np.quantile(elapsed,.99,method="higher"))*us,
                max_us=int(elapsed.max())*us,
                mean_v_service_us=float(np.mean([r["v_update_ticks"]+r["av_ticks"] for r in rows]))*us,
                v_arrival_row_conflicts=sum(r["row_conflicts"] for r in rows),
                v_arrival_row_hits=sum(r["row_hits"] for r in rows),
                peak_channel_foreground_reqs=max(r["max_channel_requests"] for r in rows))


def sum_field(rows, field):
    return sum(r[field] for r in rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("fixed","remap","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    variant={}
    for label,path in (("fixed",args.fixed),("remap",args.remap)):
        if read_json(path/"execution.json")["exit_code"]:
            raise ValueError(f"Native {label} did not finish")
        manifest=read_json(path/"manifest.json")
        proof=read_json(path/"validation.json")
        rows=read_rows(path/"steps.csv")
        data=np.load(path/"av-fp16.npy",allow_pickle=False)
        if (not proof["native_foreground_v_bitwise"] or manifest["variant"]!=label
                or len(rows)!=len(data) or len(rows)!=manifest["steps"] or not np.isfinite(data).all()):
            raise ValueError("Bad native C experiment evidence")
        for row in rows:
            if (row["background_ticks"]!=row["hidden_ticks"]+row["exposed_ticks"]
                    or row["duration_ticks"]!=row["shared_gpu_ticks"]+row["v_update_ticks"]+
                    row["av_ticks"]+row["mirror_ticks"]+row["exposed_ticks"]):
                raise ValueError("A C critical-path interval overlaps or is missing")
        variant[label]=manifest,proof,rows,data
    a,pa,ra,da=variant["fixed"]
    b,pb,rb,db=variant["remap"]
    comparable=("steps","source_sha256","weights_sha256","batch","input_length","kv_capacity","tick_hz")
    if any(a[k]!=b[k] for k in comparable):
        raise ValueError("The C arms do not have the same workload")
    if any(pa[k]!=pb[k] for k in ("reserved_physical_bytes","reserved_table_bytes","native_setup_ticks")):
        raise ValueError("The C arms did not reserve the same space")
    if da.shape!=db.shape or da.tobytes()!=db.tobytes():
        raise ValueError("C changes the logical AV outputs")
    if not pb["native_migrated_kv_bitwise_and_inactive_block_cleared"]:
        raise ValueError("The physical remapped KV was not verified")
    for u,v in zip(ra,rb,strict=True):
        if any(u[k]!=v[k] for k in ("step","context","shared_gpu_ticks",
                                   "foreground_v_reads","foreground_v_writes")):
            raise ValueError("The foreground workload differs between C arms")
    begin=pb["completed_switch_after"]+1
    if ([r["active_at_av"] for r in rb] != [0]*begin+[1]*(len(rb)-begin)
            or not 0<begin<len(rb)
            or pb["copied_bytes"]!=sum_field(rb,"words")*32
            or (begin>4 and not pb["mirrored_words"])):
        raise ValueError("The Active/Shadow lifecycle is incomplete")
    hz=a["tick_hz"]
    summary_a,summary_b=metrics(ra,hz),metrics(rb,hz)
    report=dict(
        overall={"fixed":summary_a,"remap":summary_b},
        post_commit={"fixed":metrics(ra[begin:],hz),"remap":metrics(rb[begin:],hz)},
        mean_difference_percent=(summary_b["total_ms"]/summary_a["total_ms"]-1)*100,
        p99_reduction_percent=(1-summary_b["p99_us"]/summary_a["p99_us"])*100,
        copied_and_mirrored=dict(
            copy_bytes_each_direction=pb["copied_bytes"],
            mirrored_words=pb["mirrored_words"],
            copy_read_cycles=sum_field(rb,"read_cycles"),
            copy_write_cycles=sum_field(rb,"write_cycles"),
            clear_cycles=sum_field(rb,"clear_cycles"),
            background_us=sum_field(rb,"background_ticks")/hz*1e6,
            hidden_us=sum_field(rb,"hidden_ticks")/hz*1e6,
            exposed_us=sum_field(rb,"exposed_ticks")/hz*1e6,
            mirror_us=sum_field(rb,"mirror_ticks")/hz*1e6),
        serial_background_sensitivity_percent=(
            (sum_field(rb,"duration_ticks")+sum_field(rb,"hidden_ticks")) /
            sum_field(ra,"duration_ticks") - 1) * 100,
        commit_after=begin-1,verified_equal_av_steps=len(ra),
        new_layout=dict(swaps=len(b["switch_design"]["swaps"]),receipt=str(args.remap/"frozen-layout.json")),
        timing_scope="One native AV and V maintenance path inside a matched full-model GPU trace. "
                     "Overlap allowed only inside otherwise GPU-only suffix. "
                     "p99 uses the higher sample convention; sample count and maximum are reported separately.",
        source_scope="New user-authorized layout. Manuscript layout and original numeric calibration unavailable.",
        files_sha256={str(folder/name):sha(folder/name) for folder in (args.fixed,args.remap)
                      for name in ("manifest.json","execution.json","steps.csv","bank-events.csv","av-fp16.npy",
                                   "validation.json")})
    write_json(args.output,report)
    print(args.output)


if __name__=="__main__":
    main()
