#!/usr/bin/env python3
"""Check native K consistency when the copy window ends before migration."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from paise.ablation_reviewer import packed_attention
from paise.atu_streaming import streamed_input
from paise.c_key_migration import KEY, ResidentKeyStudyExecutor, key_slots, slot_words
from paise.hardware import Hardware
from paise.layout import Layout
from paise.model import SPECS
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


def run():
    study=ROOT/"results/reproduction-active-output-20261117"
    plan=json.loads((study/"longer-plan.json").read_text())
    hw=Hardware(ROOT/plan["hardware"])
    spec=replace(SPECS["gpt2_small"],layers=1)
    backend=StudyBackend(hw,ROOT,ROOT/"build/active-remap/libpaise_study.so")
    try:
        stats=Statistics(backend)
        ex=ResidentKeyStudyExecutor(spec,hw,backend,stats,"paise",8,768,
            offload_policy="as_only",pim_kv_capacity=1024,
            frontend="atu_forward",output_path="active",atu_parameters=plan["atu_parameters"],
            verify_pim=True,key_layout="migrate",decode_steps=16,
            copy_overlap="gpu-tail",copy_policy="fill-idle")
        layout=Layout(96,1024,64,64,4)
        values=((np.arange(96*1024*64).reshape(96,1024,64)%7+1)/1024).astype(np.float16)
        values[:,771:]=0
        layout.pack(values)
        ex.layouts[0,KEY]=layout
        ex.plan={0:{KEY:"pim"}}
        ex.swaps,ex.busy,ex.ready=key_slots(layout,768,16)
        ex.n_words=16
        ex.chunk_words=512
        ex.pim_clock=hw.pim["cycle_ticks"]
        ex.live_at_commit=3
        ex.src,ex.dst=slot_words(ex.swaps,3,16)
        backend.load("0."+KEY,layout)

        class Cache:
            length=771

        cache=Cache()
        ex.previous_tail_ticks=1
        ex.set_phase("decode",3)
        ex._copy_step(cache)
        assert ex.cursor==512 and len(ex.copied)==512
        assert ex.proof["commit_after_step"] is None
        query=((np.arange(96*64).reshape(8,12,1,64)%7+1)/16).astype(np.float16)
        vector=query.reshape(96,64)

        def verify_query(context):
            got=ex._pim_attention(KEY,0,values[:,:context].reshape(8,12,context,64),query)
            plain=Layout(96,1024,64,64,4)
            plain.pack(values)
            expected=packed_attention(plain,streamed_input(plain,vector,64),context)
            assert got.reshape(96,context).tobytes()==expected.tobytes()

        verify_query(771)
        update=((np.arange(96*64).reshape(96,64)%5+1)/512).astype(np.float16)
        values[:,771]=update
        words,masks,payload=layout.k_update(771,update)
        assert all(mask==65535 for mask in masks)
        backend.update("0."+KEY,words,masks,payload)
        cache.length=772
        ex.set_phase("decode",4)
        ex._copy_step(cache)
        assert ex.proof["commit_after_step"]==4 and ex.src.size==768
        assert ex.layouts[0,KEY].unpack().tobytes()==values.tobytes()
        verify_query(772)
        proof=ex.verify_key_layout(cache)
        assert proof["verified_layers"]==1
        report=dict(native_bitwise_queries=ex.pim_reference_checks,
                    partial_words_before_next_update=512,final_copied_words=768,
                    dynamically_added_words=192,commit_after_step=4,
                    verified_layers=proof["verified_layers"],
                    scope="Functional regression only; shortened copy budget is not a performance result.")
        print(json.dumps(report,indent=2))
        return report
    finally:
        backend.close()


if __name__=="__main__":
    run()

