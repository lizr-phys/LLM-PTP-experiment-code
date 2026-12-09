#!/usr/bin/env python3
"""Price the existing same-bank migration with physical native DRAM transactions."""

import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

from run_paired_atu_profiles import LIBRARY, PIM, ROOT, layouts_for, source_manifest
from run_atu_stream_probe import digest, read_json, write_json
from paise.hardware import Hardware
from paise.ptp_address import pim_word_address


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "plan", "fixture-proof", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT/"results") or output == ROOT/"results":
        parser.error("Use a new directory under results/")
    output.mkdir()
    plan = read_json(args.plan)
    hw_path = (ROOT/plan["hardware"]).resolve()
    hw = Hardware(hw_path)
    profile = read_json(args.fixture_proof)
    scope = profile["fixture"]
    params = profile["parameters"]
    before = scope["source_grain"]
    after = scope["target_grain"]
    size = scope["granularity_bytes"]
    if size != 16384 or not scope["frame_check"]["channel_bank_column_preserved"]:
        raise ValueError("Select the existing approved same-bank fixture")
    result, sources = source_manifest(args.source.resolve(), plan, hw_path)
    geometry = layouts_for(result, plan, hw)
    layout = geometry["v"]
    # Follow the original paired probe's K then V allocation, on empty scratch DRAM.
    base_row = geometry["k"].span_rows
    active = plan["input_length"] + params["trigger_after_token"]
    with np.load(args.source/"numerical.npz", allow_pickle=False) as arrays:
        cache = arrays["v"][0].reshape(layout.matrices, -1, layout.rows)
        logical = np.zeros((layout.matrices, layout.rows, layout.cols), dtype=np.float16)
        logical[:, :, :active] = cache[:, :active].transpose(0, 2, 1)
    layout.pack(logical)
    lane_image = layout.image.view(np.uint16).reshape(-1, 16)
    word_count = size // 32
    data = lane_image[before*word_count:(before+1)*word_count]
    if data.size != size//2 or not np.any(data & 0x7fff):
        raise ValueError("Copy fixture should contain captured nonzero KV")
    data.astype("<u2", copy=False).tofile(output/"grain-fp16.bin")
    chunk = params["copy_chunk_words"]
    rate = hw.gpu["gpu_pim_bandwidth_GBs"] * hw.pim_cycle_ns
    paths = (hw_path, ROOT/hw.pim["device_ini"], ROOT/hw.pim["system_ini"],
             Path(__file__), ROOT/"tests/remap_copy_probe.cpp", LIBRARY,
             args.plan.resolve(), args.fixture_proof.resolve(),
             ROOT/"src/pim/native_copy.h", ROOT/"src/pim/study_memory.h")
    with (output/"copy.txt").open("x") as file:
        file.write(f"{word_count} {chunk} {hw.pim['memory_mib']} {rate:.15g}\n")
        for offset in range(word_count):
            left, right = (pim_word_address(grain*word_count + offset, 0, layout.physical_cols,
                                           layout.channels, base_row) for grain in (before, after))
            if right["row"] >= hw.pim["data_rows"]:
                raise ValueError("C fixture escapes the original DRAM row budget")
            file.write(f"{left['address']} {right['address']}\n")
    binary = output/"remap-copy-probe"
    build = ["/usr/bin/g++","-std=c++14","-O2","-I",str(PIM/"src"),"-I",str(PIM/"lib"),
             "-I",str(ROOT/"src/pim"),
             str(ROOT/"tests/remap_copy_probe.cpp"),str(LIBRARY),"-lpthread",
             "-Wl,--wrap=_ZN7DRAMSim24MultiChannelMemorySystem10addBarrierEi","-o",str(binary)]
    command = [str(binary), str(paths[1]), str(paths[2]), str(output)]
    write_json(output/"manifest.json", dict(argv=command, compile_argv=build,
        inputs_sha256={str(p):digest(p) for p in paths}, capture_sources_sha256=sources,
        generated_inputs_sha256={name:digest(output/name) for name in ("copy.txt","grain-fp16.bin")},
        source_grain=before,target_grain=after,base_row=base_row,tick_hz=hw.tick_hz,
        cycle_ticks=hw.pim["cycle_ticks"],chunk_words=chunk,scope="Native same-bank data copy on idle scratch DRAM"))
    with (output/"compile.log").open("x") as log:
        subprocess.run(build,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=90,check=True)
    log=output/"stdout.log"
    with log.open("x") as stream:
        status=subprocess.run(command,cwd=output,stdout=stream,stderr=subprocess.STDOUT,timeout=180)
    write_json(output/"execution.json", dict(exit_code=status.returncode,argv=command))
    status.check_returncode()
    rows=[]
    checked=0
    for line in log.read_text().splitlines():
        fields=line.split()
        if fields and fields[0]=="COPY":
            offset,count,rd,wr=map(int,fields[1:])
            rows.append(dict(offset=offset,words=count,read_cycles=rd,write_cycles=wr,
                             read_bytes=count*32,write_bytes=count*32))
        if fields and fields[0]=="VERIFIED":
            checked=int(fields[1])
    if checked!=word_count or sum(r["words"] for r in rows)!=word_count:
        raise ValueError("Physical migration interval did not close")
    with (output/"chunks.csv").open("x",newline="") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    copy_ticks=sum(r["read_cycles"]+r["write_cycles"] for r in rows)*hw.pim["cycle_ticks"]
    write_json(output/"validation.json", dict(copy_cycles=copy_ticks//hw.pim["cycle_ticks"],
        copy_us=copy_ticks/hw.tick_hz*1e6, read_bytes=size,write_bytes=size,
        data_and_source_bitwise=True, chunk_count=len(rows),
        scope="Native copy service only. Foreground interference, bank redistribution, and formal Fig. 9 are outside the approved fixture."))
    print(output/"validation.json")


if __name__=="__main__":
    main()
