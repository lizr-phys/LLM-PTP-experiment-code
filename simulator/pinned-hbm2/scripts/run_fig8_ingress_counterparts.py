#!/usr/bin/env python3
"""Measure all three manuscript ingress lengths on real causal GPT-2 operands."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess

from run_atu_stream_probe import digest, read_json, write_json
from run_active_output_probe import compile_probe, run_case, validate
from run_paired_atu_profiles import LIBRARY, PROBE, ROOT, make_fixture, source_manifest
from paise.active_output import AttentionOutput
from paise.hardware import Hardware


VARIANTS = (
    ("dla-full", "dla", False),
    ("dla-active", "dla", True),
    ("direct-active", "direct", True),
    ("forward-active", "stream-compact", True),
)
FIG8_REFERENCE = {128: (1.039, 1.74), 256: (1.075, 2.21), 512: (1.143, 2.56)}


def compare_length(work, binary, source, result, baseline, hw, context):
    spec = dict(baseline, input_length=context, output_length=1)
    work.mkdir()
    geometry, raw, expected = make_fixture(work, source, spec, result, hw, 1)
    plan = {}
    for op, key in (("as","k"),("av","v")):
        plan[0,op]=AttentionOutput.from_layout(geometry[key],context)
        plan[0,op].rows.astype("<u4",copy=False).tofile(work/"fixture"/f"0-{op}-output-rows")
    write_json(work/"fixture-sha256.json", {p.name:digest(p) for p in sorted((work/"fixture").iterdir())})
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(run_case,work,binary,variant,raw) for variant in VARIANTS]
        timings = dict(t.result() for t in tasks)
    operations={(row["step"],row["operation"]):row for row in raw}
    checked=validate(work,hw,plan,operations,expected,timings,None)
    return checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","plan","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    source,out=args.source.resolve(),args.output.resolve()
    if not out.is_relative_to(ROOT/"results") or out==ROOT/"results":
        parser.error("Use a new directory under results/")
    out.mkdir()
    baseline=read_json(args.plan)
    hw_path=(ROOT/baseline["hardware"]).resolve()
    hw=Hardware(hw_path)
    result,source_proof=source_manifest(source,baseline,hw_path)
    files=(Path(__file__),PROBE,LIBRARY,ROOT/"src/pim/study_memory.h",hw_path,args.plan.resolve(),
           ROOT/hw.pim["device_ini"],ROOT/hw.pim["system_ini"],
           ROOT/"scripts/run_active_output_probe.py",ROOT/"src/paise/active_output.py",
           ROOT/"scripts/run_paired_atu_profiles.py")
    write_json(out/"manifest.json",dict(
        source=str(source),source_sha256=source_proof,inputs_sha256={str(p):digest(p) for p in files},
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        contexts=list(FIG8_REFERENCE), tick_hz=hw.tick_hz,weights_sha256=result["weights_sha256"],
        scope="128/256 are actual causal prefill operand slices; 512 is first decode. "
              "Fixed KV capacity and complete native AS/AV for numeric checks. "
              "Measure the common ingress-to-last-link-ready interval, excluding subsequent native work."))
    binary=compile_probe(out)
    detail=[]
    summary=[]
    for ctx,(paper_atu,paper_dla) in FIG8_REFERENCE.items():
        rows=compare_length(out/f"s{ctx}",binary,source,result,baseline,hw,ctx)
        detail.extend(rows)
        subtotal={label:sum(r["ingress_ready_ticks"] for r in rows if r["case"]==label)
                  for label in ("direct-active","forward-active","dla-active")}
        direct=subtotal["direct-active"]
        summary.append(dict(context=ctx,direct_us=direct/hw.tick_hz*1e6,
            atu_us=subtotal["forward-active"]/hw.tick_hz*1e6,
            dla_us=subtotal["dla-active"]/hw.tick_hz*1e6,
            atu_norm=subtotal["forward-active"]/direct,dla_norm=subtotal["dla-active"]/direct,
            manuscript_atu_norm=paper_atu,manuscript_dla_norm=paper_dla))
        print("VERIFIED",ctx,summary[-1],flush=True)
    for name,rows in (("fig8-counterparts.csv",summary),("phase-detail.csv",detail)):
        with (out/name).open("x",newline="") as stream:
            w=csv.DictWriter(stream,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write_json(out/"validation.json",dict(contexts=len(summary),bitwise_checks=len(detail),
        calibrated_to_manuscript=False, physically_identical_grf_uploads=True))


if __name__=="__main__":
    main()
