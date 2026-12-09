#!/usr/bin/env python3
"""Qualify FC routes at the current paired point using actual first-layer inputs.

Raw PIM dot and transport are measured without initial DLA, GPU input DLA, or
bias cost. A slower raw path therefore rules out FC in this local geometry.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

from run_active_paise import ROOT, read_json, sha, write_json
from paise.ablation_reviewer import packed_attention
from paise.active_output import AttentionOutput
from paise.active_study import ActiveStudyExecutor
from paise.atu_streaming import streamed_input
from paise.hardware import Hardware
from paise.model import FunctionalExecutor, KVCache, SPECS, Transformer
from paise.pretrained import GPT2Weights
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


class CapturedFirstLayer(Exception):
    pass


class Capture(FunctionalExecutor):
    def __init__(self):
        super().__init__()
        self.fc = {}

    def linear(self, name, layer, x, weights, bias=None):
        if layer == 0:
            self.fc[name] = (x.reshape(-1,x.shape[-1]).copy(), weights)
            if name == "ffn_down":
                raise CapturedFirstLayer
        return super().linear(name,layer,x,weights,bias)


def run(args, out):
    plan = read_json(args.plan)
    source = args.source.resolve()
    reference = read_json(source/"result.json")
    hw = Hardware(ROOT/plan["hardware"])
    spec = SPECS[plan["model"]]
    target_batch = plan["batch"] if args.batch_size is None else args.batch_size
    if not 1 <= target_batch <= plan["batch"]:
        raise ValueError("The FC subset must fit the canonical captured batch")
    weights = GPT2Weights(ROOT/plan["weights_dir"])
    if weights.sha256 != reference["weights_sha256"] or plan["input_length"] != 768:
        raise ValueError("The FC qualification source differs")
    prefix = plan["input_length"]-1
    cache = KVCache(spec,plan["batch"],plan["kv_capacity"])
    capture = Capture()
    with np.load(source/"numerical.npz",allow_pickle=False) as data:
        cache.k[0,:,:,:prefix] = data["k"][0,:,:,:prefix]
        cache.v[0,:,:,:prefix] = data["v"][0,:,:,:prefix]
        token = data["prompt"][:,-1:]
    cache.length = prefix
    model = Transformer(spec,plan["seed"],capture,weights=weights)
    try:
        model.forward(token,cache)
    except CapturedFirstLayer:
        pass
    if set(capture.fc) != {"qkv","projection","ffn_up","ffn_down"}:
        raise ValueError("The genuine first-layer FC capture is incomplete")
    with np.load(source/"attention-inputs.npz",allow_pickle=False) as attention:
        if model.last_attention[0].tobytes() != attention["p_s768_l0"].tobytes():
            raise ValueError("The first-layer function differs from the canonical GPU decode")
    np.savez(out/"fc-inputs.npz",**{name:values[0] for name,values in capture.fc.items()})
    write_json(out/"manifest.json",dict(
        source=str(source),plan=plan,effective_batch=target_batch,weights_sha256=weights.sha256,argv=sys.argv,
        inputs_sha256={str(path):sha(path) for path in (
            Path(__file__),args.plan,args.library,ROOT/"src/pim/study_memory.h",
            ROOT/"src/pim/attention_session.cpp",source/"numerical.npz",
            source/"attention-inputs.npz",ROOT/"src/paise/hardware.py",
            ROOT/"src/paise/active_output.py",ROOT/"src/paise/active_study.py")},
        scope="Actual layer-0 operands. Full physical FC shape, native dot and output transfer, common fused reduction. "
              "Initial DLA, GPU input DLA, and bias cost omitted to obtain an optimistic PIM route qualification."))
    rows = []
    for name,(vector,matrix) in capture.fc.items():
        vector=vector[:target_batch]
        for frontend in ("direct","atu_forward"):
            backend = StudyBackend(hw,ROOT,args.library)
            try:
                stats = Statistics(backend)
                ex = ActiveStudyExecutor(spec,hw,backend,stats,"paise",target_batch,768,
                    frontend="atu_forward",output_path="active",atu_parameters=plan["atu_parameters"])
                layout = ex.geometry()[name]
                layout.pack(np.broadcast_to(matrix,(layout.matrices,*matrix.shape)))
                ex.layouts[0,name] = layout
                backend.elapse(reference["timing"]["start_tick"])
                before_load = backend.now()
                backend.load(name,layout)
                load_ticks = backend.now()-before_load
                packed = streamed_input(layout,vector,layout.cols)
                templates,lanes,timing = ex._query_profile(name,layout.cols)
                selected = AttentionOutput.from_layout(layout,layout.rows)
                begin = backend.now()
                partial,receipt = backend.query(name,packed,timing,templates,lanes,
                    layout.physical_rows,selected=selected.rows,gated=2 if frontend=="atu_forward" else 0)
                native_ticks = backend.now()-begin
                result = selected.reduce(partial)
                expected = packed_attention(layout,packed,layout.rows)
                if result.tobytes()!=expected.tobytes() or not np.isfinite(result).all():
                    raise ValueError("Native FC mismatch at "+name+" "+frontend)
                gpu = hw.linear(matrix.shape[0],matrix.shape[1],target_batch,with_bias=True).upper_ticks
                reduction = selected.cost(hw).upper_ticks
                rows.append(dict(operator=name,frontend=frontend,gpu_ticks=gpu,
                    native_query_ticks=native_ticks,fused_reduce_ticks=reduction,
                    optimistic_pim_ticks=native_ticks+reduction,load_ticks=load_ticks,
                    physical_bytes=layout.physical_bytes,upload_bytes=packed.nbytes,
                    output_bytes=selected.bytes,bitwise=True,
                    optimistic_pim_over_gpu=(native_ticks+reduction)/gpu))
                print(name,frontend,rows[-1],flush=True)
            finally:
                backend.close()
    write_json(out/"result.json",dict(rows=rows,source_capture_bitwise=True,
        all_optimistic_pim_slower=all(row["optimistic_pim_ticks"]>row["gpu_ticks"] for row in rows),
        tick_hz=hw.tick_hz,effective_batch=target_batch,scope="Route qualification for one batch subset of genuine layer-0 operands."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","plan","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--library",type=Path,default=ROOT/"build/active-remap/libpaise_study.so")
    parser.add_argument("--batch-size",type=int)
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir()
    start=time.monotonic()
    code=1
    try:
        run(args,out)
        code=0
    finally:
        write_json(out/"execution.json",dict(exit_code=code,wall_seconds=time.monotonic()-start))


if __name__=="__main__":
    main()

