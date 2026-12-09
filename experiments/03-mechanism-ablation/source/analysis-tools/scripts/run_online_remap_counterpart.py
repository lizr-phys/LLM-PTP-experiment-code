#!/usr/bin/env python3
"""Measure a new native bank-balancing layout using Active/Shadow migration.

One V path is replaced in the real, fixed full-model operator trace. Both arms
execute all native V updates, AV math, physical transfers and fusion at layer 0.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_active_paise import ROOT, read_json, sha, write_json
from run_paired_atu_profiles import layouts_for, source_manifest
from paise.active_study import ATTENTION, ActiveStudyExecutor
from paise.c_online_layout import SwappedVLayout, balance_observed_channels, live_slot_words
from paise.hardware import Hardware
from paise.model import SPECS
from paise.statistics import Statistics
from paise.study_backend import StudyBackend


WARMUP = 4
WORDS_PER_CHUNK = 512
OPERATOR = ATTENTION[1]
TENSOR = f"0.{OPERATOR}"


def common_gpu_intervals(source, steps):
    spans = {}
    with (source/"operators.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["phase"] != "decode" or row["layer"] != "0":
                continue
            token = int(row["token"])
            if row["name"] in ("kv.canonical", OPERATOR):
                spans.setdefault(token, {})[row["name"]] = {
                    t: int(row[t]) for t in ("start_tick","end_tick")}
    with (source/"tokens.csv").open(newline="") as stream:
        tokens = list(csv.DictReader(stream))[:steps]
    if len(tokens) != steps:
        raise ValueError("The paired GPU trace has too few timesteps")
    intervals = []
    for index, row in enumerate(tokens):
        kv = spans[index]["kv.canonical"]["end_tick"]
        av = spans[index][OPERATOR]
        phases = kv-int(row["start_tick"]), av["start_tick"]-kv, int(row["end_tick"])-av["end_tick"]
        if min(phases) < 0:
            raise ValueError("GPU operator boundaries do not close")
        intervals.append(phases)
    return intervals


def render_layout(layout, canonical, context):
    logical = np.zeros((layout.matrices,layout.rows,layout.cols), dtype=np.float16)
    logical[:,:,:context] = canonical[:,:context].transpose(0,2,1)
    return layout.pack(logical)


def write_bank_counts(out, events):
    with (out/"bank-events.csv").open("x",newline="") as stream:
        names=("step","phase","channel","bank","read_requests","write_requests","row_hits","row_conflicts")
        writer=csv.writer(stream)
        writer.writerow(names)
        for step, phase, counts in events:
            for channel, bank in np.argwhere(counts.sum(axis=2)>0):
                writer.writerow((step,phase,int(channel),int(bank),*(int(x) for x in counts[channel,bank])))


class Migration:
    def __init__(self, executor, maps, rows_src, rows_dst, static_layout, canonical, verify_rows):
        self.verify_src,self.verify_dst=verify_rows
        self.executor=executor
        self.backend=executor.backend
        self.src=rows_src
        self.dst=rows_dst
        self.remapped=SwappedVLayout(static_layout, maps)
        self.canonical=canonical
        self.cursor=0
        self.active=False
        self.started=False
        self.copied={}
        self.pim_clock=self.executor.hw.pim["cycle_ticks"]
        self.commit_after=None
        self.metadata_events=[]
        self.map_rows=static_layout.matrices*static_layout.column_blocks
        self.changed_entries=2*len(maps)

    def mirror_update(self, words, masks, payload):
        if not self.started or self.active:
            return 0,0
        selected = [i for i,word in enumerate(words) if int(word) in self.copied]
        if not selected:
            return 0,0
        target = [self.copied[int(words[i])] for i in selected]
        selected_masks = [masks[i] for i in selected]
        partial = np.asarray(payload,dtype=np.uint16).reshape(-1,16)[selected]
        lanes = sum(int(m).bit_count() for m in selected_masks)
        p=self.executor.atu.params
        descriptor_bytes=10*len(selected)+2*lanes
        # Reuse the foreground FP16 values. Issue the selected shadow metadata
        # and the physical masked read/modify/write under the common resources.
        local_cycles=math.ceil(descriptor_bytes/p["local_bytes_per_cycle"])
        lookup_cycles=p["lookup_latency_cycles"]*math.ceil(len(selected)/p["lookup_ports"])
        begin=self.backend.now()
        self.backend.elapse((local_cycles+lookup_cycles)*self.pim_clock)
        merge = self.executor.hw.trace_cost(self.executor.hw.dla_model.merge(selected_masks))
        self.backend.update(TENSOR,target,selected_masks,partial,merge.upper_ticks)
        return self.backend.now()-begin,len(selected)

    def step_background(self, step, context):
        if step<WARMUP-1 or self.active:
            return dict(words=0,read_cycles=0,write_cycles=0,clear_cycles=0,meta_ticks=0)
        meta=0
        if not self.started:
            self.started=True
            p=self.executor.atu.params
            table_bytes=2*self.map_rows*p["entry_bytes"]
            patch_bytes=self.changed_entries*p["entry_bytes"]
            meta=(math.ceil((table_bytes+patch_bytes)/p["local_bytes_per_cycle"])
                  +math.ceil(self.changed_entries/p["lookup_ports"])*p["lookup_latency_cycles"])*self.pim_clock
            self.backend.elapse(meta)
            self.metadata_events.append(dict(step=step,table_copy_and_patch_bytes=table_bytes+patch_bytes,
                                             table_changed_entries=self.changed_entries,ticks=meta))
        end=min(self.cursor+WORDS_PER_CHUNK,self.src.size)
        left,right=self.src[self.cursor:end],self.dst[self.cursor:end]
        rd,wr=self.backend.copy_words(TENSOR,left,right)
        self.copied.update(zip(map(int,left),map(int,right),strict=True))
        self.cursor=end
        cleared=0
        if self.cursor==self.src.size:
            # Those old words now belong to a block that is unused throughout
            # this run. Clear their stale payload before publishing the map.
            cleared=self.backend.clear_words(TENSOR,self.src)
            render_layout(self.remapped,self.canonical,context)
            self.backend.elapse(self.pim_clock)
            self.executor.layouts[0,OPERATOR]=self.remapped
            self.executor._query_profile.cache_clear()
            self.executor._output.cache_clear()
            self.active=True
            self.commit_after=step
        return dict(words=left.size,read_cycles=rd,write_cycles=wr,clear_cycles=cleared,
                    meta_ticks=meta+(self.pim_clock if cleared else 0))

    def verify_final(self):
        if not self.active or len(self.copied)!=self.src.size:
            raise ValueError("The shadow table never committed")
        current=self.remapped.image.view(np.uint16).reshape(-1,16)
        if (self.backend.read_words(TENSOR,self.verify_dst).tobytes()!=current[self.verify_dst].tobytes()
                or np.any(self.backend.read_words(TENSOR,self.verify_src))):
            raise ValueError("Native mapped KV or the cleared inactive block is incorrect")


def run(args, out):
    source=args.source.resolve()
    plan=read_json(args.plan)
    hw_path=(ROOT/plan["hardware"]).resolve()
    hw=Hardware(hw_path)
    reference,source_hashes=source_manifest(source,plan,hw_path)
    spec=SPECS[plan["model"]]
    layout=layouts_for(reference,plan,hw)["v"]
    first=plan["input_length"]
    last=first+args.steps-1
    if not (first==512 and WARMUP<=args.steps<=256 and last<768):
        raise ValueError("C uses the declared B8 context-512 decode window and inactive final V block")
    prefill_ticks=reference["timing"]["start_tick"]
    intervals=common_gpu_intervals(source,args.steps)
    with np.load(source/"numerical.npz",allow_pickle=False) as data:
        values=data["v"][0].copy()
    canonical=values.reshape(layout.matrices,-1,layout.rows)
    if canonical.shape[1]<last:
        raise ValueError("The full-model source has too few real KV positions")
    render_layout(layout,canonical,first-1)

    evidence=[Path(__file__),ROOT/"src/paise/c_online_layout.py",ROOT/"src/paise/study_backend.py",
              ROOT/"src/paise/active_output.py",ROOT/"src/paise/active_study.py",
              ROOT/"src/paise/atu_streaming.py",ROOT/"src/pim/attention_session.cpp",
              ROOT/"src/pim/tensor_backend.h",ROOT/"src/pim/study_memory.h",
              ROOT/"src/pim/native_copy.h",ROOT/hw.pim["device_ini"],ROOT/hw.pim["system_ini"],
              hw_path,args.plan.resolve(),args.library.resolve()]
    swaps, design=[],{}
    if args.variant=="remap":
        proof=read_json(args.training/"manifest.json")
        if (proof["variant"]!="fixed" or proof["steps"]!=WARMUP or
                proof["source_sha256"]!=source_hashes or
                not read_json(args.training/"validation.json")["native_foreground_v_bitwise"]):
            raise ValueError("Need the completed native fixed-layout warmup with exact matching inputs")
        sample=args.training/"foreground-banks.npy"
        with sample.open("rb") as stream:
            training=np.load(stream,allow_pickle=False)
        # The first position 511 belongs to block 1. Actual training updates
        # 512..514 select the active growing block 2 and observe vacant block 3.
        swaps,design=balance_observed_channels(layout,2,3,training[1:])
        final_live_words=math.ceil((last-512)/16)
        initial_context=first+WARMUP-1
        live_words=math.ceil((initial_context-512)/16)
        logical_words=live_words if args.copy_policy=="live-prefix" else final_live_words
        rows_src,rows_dst=live_slot_words(swaps,0,logical_words)
        verification_rows=live_slot_words(swaps,0,final_live_words)
        chunk_count=math.ceil(rows_src.size/WORDS_PER_CHUNK)
        estimated_commit=initial_context+chunk_count-1
        if chunk_count+WARMUP>=args.steps:
            raise ValueError("The declared work does not leave post-switch observations")
        if args.copy_policy=="live-prefix" and estimated_commit>512+16*live_words:
            raise ValueError("A new 32B V word would become active before this copy can commit")
        design.update(swaps=swaps,copy_words=rows_src.size,training_steps_used=[1,2,3],
                      active_block=2,inactive_block=3,first_chunk_after_step=WARMUP-1,
                      active_token_range=[512,last-1],words_per_row=logical_words,
                      copy_policy=args.copy_policy,migration_policy=args.migration_policy,source_live_at_prepare=initial_context-512,
                      estimated_commit_context=estimated_commit if args.migration_policy=="per-step" else None,
                      one_block_per_step_commit_upper_context=estimated_commit,
                      verified_words_per_row=final_live_words)
        evidence.extend((sample,args.training/"manifest.json",args.training/"validation.json"))
        write_json(out/"frozen-layout.json",design)
    write_json(out/"manifest.json",dict(
        variant=args.variant,steps=args.steps,migration_policy=args.migration_policy,source=str(source),source_sha256=source_hashes,
        switch_design=design,inputs_sha256={str(path):sha(path) for path in evidence},
        weights_sha256=reference["weights_sha256"],batch=plan["batch"],input_length=first,
        kv_capacity=plan["kv_capacity"],tick_hz=hw.tick_hz,argv=sys.argv,
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        bank_event="A physical rank-0 data request is a conflict if its bank has a different row open at admission.",
        timing="Actual level-0 V update and AV device service; the remaining real GPU trace is matched. "
               "Copy/clear after AV overlap only with the measured GPU-only suffix."
    ))
    backend=StudyBackend(hw,ROOT,args.library)
    try:
        if backend.backend_version<3:
            raise ValueError("Build the live C backend with native bank and copy support")
        helper=Statistics(backend)
        ex=ActiveStudyExecutor(spec,hw,backend,helper,"paise",plan["batch"],first,
                               offload_policy="as_av",pim_kv_capacity=plan["kv_capacity"],
                               frontend="atu_forward",output_path="active",
                               atu_parameters=plan["atu_parameters"],verify_pim=True)
        ex.layouts[0,OPERATOR]=layout
        ex.plan={0:{OPERATOR:"pim"}}
        if swaps:
            migration=Migration(ex,swaps,rows_src,rows_dst,layout,canonical,verification_rows)
        else:
            migration=None
        backend.elapse(prefill_ticks)
        init=backend.now()
        backend.load(TENSOR,layout)
        helper.gpu("active_shadow.table_install","atu_setup",0,ex.atu.install_cost([layout,layout]))
        native_setup=backend.now()-init
        samples=[]
        all_banks=[]
        foreground=[]
        output=[]
        with np.load(source/"attention-inputs.npz",allow_pickle=False) as captures:
            for step,(prefix,between,tail) in enumerate(intervals):
                context=first+step
                pos=context-1
                start=backend.now()
                ex.set_phase("decode",step)
                backend.elapse(prefix)
                before_kv=backend.now()
                resident=ex.layouts[0,OPERATOR]
                words,masks,payload,prep,merge=ex.dla_update(resident,pos,canonical[:,pos,:],"v")
                helper.gpu("kv.v.index","atu",0,prep)
                backend.reset_bank_counts()
                ex.io_event("kv.v","transfer",0,
                    lambda:backend.update(TENSOR,words,masks,payload,merge.upper_ticks),kind="update")
                counts=backend.bank_counts()
                if (int(counts[...,0].sum())!=sum(mask!=65535 for mask in masks)
                        or int(counts[...,1].sum())!=len(words)):
                    raise ValueError("Actual bank I/O did not cover the foreground V update")
                foreground.append(counts.copy())
                all_banks.append((step,"foreground_v",counts))
                base_kv=backend.now()-before_kv
                mirror,mirror_words=0,0
                if migration is not None:
                    backend.reset_bank_counts()
                    mirror,mirror_words=migration.mirror_update(words,masks,payload)
                    if mirror_words:
                        shadow=backend.bank_counts()
                        if int(shadow[...,1].sum())!=mirror_words:
                            raise ValueError("Shadow update did not cover its active target words")
                        all_banks.append((step,"shadow_mirror",shadow))
                backend.elapse(between)
                args_av=captures[f"p_s{context}_l0"]
                before_av=backend.now()
                value=ex._pim_attention(OPERATOR,0,values[:,:,:context,:],args_av)
                output.append(value.copy())
                av=backend.now()-before_av
                before_tail=backend.now()
                active_at_query=bool(migration and migration.active)
                bg=dict(words=0,read_cycles=0,write_cycles=0,clear_cycles=0,meta_ticks=0)
                if migration is not None:
                    backend.reset_bank_counts()
                    bg=migration.step_background(step,context)
                    if args.migration_policy=="fill-idle" and step>=WARMUP-1:
                        # Schedule using only the preceding observed GPU-only suffix.
                        # A bounded chunk can overrun this estimate; actual exposure is charged below.
                        budget=intervals[step-1][2]
                        while not migration.active and backend.now()-before_tail<budget:
                            extra=migration.step_background(step,context)
                            if not extra["words"]:
                                raise ValueError("An idle-window copy failed to advance")
                            for field in bg:
                                bg[field]+=extra[field]
                    if bg["words"]:
                        data_copy=backend.bank_counts()
                        if int(data_copy[...,0].sum())!=bg["words"]:
                            raise ValueError("Physical copy did not read the planned words")
                        all_banks.append((step,"background",data_copy))
                background=backend.now()-before_tail
                backend.elapse(max(0,tail-background))
                elapsed=backend.now()-start
                expected=prefix+base_kv+mirror+between+av+max(background,tail)
                if expected!=elapsed:
                    raise ValueError("C foreground/overlap accounting does not close")
                samples.append(dict(step=step,context=context,active_at_av=int(active_at_query),
                    active_after_tail=int(bool(migration and migration.active)),duration_ticks=elapsed,
                    v_update_ticks=base_kv,mirror_ticks=mirror,mirror_words=mirror_words,av_ticks=av,
                    shared_gpu_ticks=prefix+between+tail,background_ticks=background,
                    hidden_ticks=min(background,tail),exposed_ticks=max(0,background-tail),
                    foreground_v_reads=int(counts[...,0].sum()),foreground_v_writes=int(counts[...,1].sum()),
                    row_conflicts=int(counts[...,3].sum()), row_hits=int(counts[...,2].sum()),
                    max_channel_requests=int(counts[...,:2].sum(axis=(1,2)).max()),**bg))
                print("STEP",step,elapsed,"BANK_CONFLICTS",samples[-1]["row_conflicts"],
                      "VERSION",samples[-1]["active_after_tail"],flush=True)

        if not ex.pim_reference_checks==args.steps:
            raise ValueError("Missing native AV arithmetic reference")
        if migration is not None:
            migration.verify_final()
            if migration.commit_after>=WARMUP and sum(s["mirror_words"] for s in samples)==0:
                raise ValueError("A multi-window route omitted a racing foreground update")
        np.save(out/"av-fp16.npy",np.stack(output),allow_pickle=False)
        np.save(out/"foreground-banks.npy",np.stack(foreground),allow_pickle=False)
        write_bank_counts(out,all_banks)
        with (out/"steps.csv").open("x",newline="") as stream:
            writer=csv.DictWriter(stream,list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
        write_json(out/"validation.json",dict(
            native_foreground_v_bitwise=True,steps=len(samples),migration_policy=args.migration_policy,prefill_ticks=prefill_ticks,
            native_setup_ticks=native_setup,native_av_oracle_checks=ex.pim_reference_checks,
            reserved_physical_bytes=layout.physical_bytes,
            reserved_table_bytes=2*layout.matrices*layout.column_blocks*ex.atu.params["entry_bytes"],
            completed_switch_after=migration.commit_after if migration else None,
            native_migrated_kv_bitwise_and_inactive_block_cleared=bool(migration),
            metadata_events=migration.metadata_events if migration else [],
            copied_bytes=sum(s["words"]*32 for s in samples),
            mirrored_words=sum(s["mirror_words"] for s in samples)))
        print(out/"validation.json",flush=True)
    finally:
        backend.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for label in ("source","plan","output"):
        parser.add_argument("--"+label,type=Path,required=True)
    parser.add_argument("--steps",type=int,default=32)
    parser.add_argument("--variant",choices=("fixed","remap"),required=True)
    parser.add_argument("--training",type=Path)
    parser.add_argument("--copy-policy",choices=("decode-window","live-prefix"),default="decode-window")
    parser.add_argument("--migration-policy",choices=("per-step","fill-idle"),default="per-step")
    parser.add_argument("--library",type=Path,default=ROOT/"build/active-remap/libpaise_study.so")
    args=parser.parse_args()
    if args.variant=="remap" and args.training is None:
        parser.error("The remap arm needs verified native calibration")
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/"results") or out==ROOT/"results":
        parser.error("Use a new output directory under results/")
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
