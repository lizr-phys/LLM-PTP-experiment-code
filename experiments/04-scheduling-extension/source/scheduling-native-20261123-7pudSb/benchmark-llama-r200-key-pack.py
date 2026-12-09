"""Verify a full-word, order-preserving host K packing fast path."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import file_digest,sha256
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from time import monotonic_ns,process_time_ns
from types import SimpleNamespace

import numpy as np

from paise.active_study import ActiveStudyExecutor
from paise.atu_pipeline import AtuRequestPipeline
from paise.layout import Layout


HERE=Path(__file__).resolve().parent
REFERENCE=Layout.k_update
TEST_SEED=71517


def key_update(layout, position, keys):
    """Preserve the original word order and received FP16 bytes."""
    if (type(layout) is not Layout or keys.shape!=(layout.matrices,layout.cols)
            or keys.dtype!=np.float16 or layout.matrices%layout.group
            or layout.cols%layout.fragment or not 0<=position<layout.rows):
        return REFERENCE(layout,position,keys)
    fragments=layout.cols//layout.fragment
    groups=layout.matrices//layout.group
    rows=np.arange(groups)*layout.channels_per_group*64+position
    word_count=layout.physical_cols//16
    words=rows[:,None]*word_count+np.arange(fragments)
    lanes=keys.view(np.uint16).reshape(groups,layout.group,fragments,layout.fragment)
    packed=lanes.transpose(0,2,1,3).reshape(groups,fragments*16)
    layout.image.view(np.uint16)[rows,:fragments*16]=packed
    return words.ravel().tolist(),[65535]*words.size,packed.ravel().tolist()


@contextmanager
def install():
    previous=Layout.k_update
    if previous is not REFERENCE:
        raise ValueError("The K packer already has a different active adapter")
    Layout.k_update=key_update
    try:
        yield
    finally:
        Layout.k_update=previous


def time_once(fn):
    c0,w0=process_time_ns(),monotonic_ns()
    data=fn()
    return data,(process_time_ns()-c0,monotonic_ns()-w0)


def fingerprint(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def image_digest(x):
    return sha256(memoryview(x).cast("B")).hexdigest()


def compare(cap,matrices,width,channels,executor,positions,rng):
    a=Layout(matrices,cap,width,channels,4)
    b=Layout(matrices,cap,width,channels,4)
    for layout in (a,b):
        layout.image.view(np.uint16).fill(0x3155)
    times=[[],[]]
    counts=set()
    for n,position in enumerate(positions):
        bits=rng.integers(0,65536,size=(matrices,width),dtype=np.uint16)
        keys=bits.view(np.float16)
        def old():
            return ActiveStudyExecutor.dla_update(executor,a,position,keys,"k")
        def new():
            with install():
                return ActiveStudyExecutor.dla_update(executor,b,position,keys,"k")
        if n%2:
            candidate,t_new=time_once(new)
            original,t_old=time_once(old)
        else:
            original,t_old=time_once(old)
            candidate,t_new=time_once(new)
        if candidate!=original:
            raise ValueError(f"Data, addresses, masks or prices differ at C{cap} K{position}")
        if len(original[0])*16!=len(original[2]):
            raise ValueError("Unclosed masked-update output")
        counts.add(len(original[0]))
        times[0].append(t_old)
        times[1].append(t_new)
    old_bits,new_bits=(image_digest(l.image) for l in (a,b))
    if old_bits!=new_bits:
        raise ValueError(f"Resident image changed at capacity {cap}")
    cpu=[median(t[0] for t in pack)/1e6 for pack in times]
    wall=[median(t[1] for t in pack)/1e6 for pack in times]
    return dict(capacity=cap,heads_in_batch=matrices,words_per_step=sorted(counts),positions=positions,
                same_payload_masks_image_and_cost=True,image_bits_sha256=old_bits,
                median_cpu_ms=cpu,median_wall_ms=wall,host_cpu_saved_ms_per_decode_layer_step=cpu[0]-cpu[1])


def main(out):
    long=run_path(str(HERE/"run-llama-long-graph.py"))
    spec,hw,plans,_,source=long["context_prior"]()
    config=long["load"](long["FROZEN"].full.BASELINE)
    params=config["atu_parameters"]
    native=SimpleNamespace(frontend="atu_forward",phase="decode",
                           atu=AtuRequestPipeline(hw,params),hw=hw)
    rng=np.random.default_rng(TEST_SEED)
    initial,steps=long["CONTEXT"],long["STEPS"]
    position_bank=sorted(set(range(initial-1,initial+steps-1,8))|
                         {initial+steps-2,1023,1024,1087,1088,1151,1152,1215,1216})
    records=[]
    for cap in (plans[0].profiles[0].capacity,plans[1].profiles[0].capacity):
        row=compare(cap,long["BATCH"]*spec.heads,spec.head_dim,hw.pim["channels"],native,position_bank,rng)
        records.append(row)
        print(cap,row["median_cpu_ms"],row["median_wall_ms"],flush=True)
    partial=compare(67,5,11,hw.pim["channels"],native,[0,63,64,66],rng)
    report=dict(status="passed",scope="Host-only full-word packing, matched FP16 bits and DLA/ATU update prices",
                seed=TEST_SEED,hardware_sha256=fingerprint(hw.path),source_sha256=fingerprint(Path(__file__)),
                sample_sources=source,target_capacities=records,fallback_partial_group=partial)
    out.parent.mkdir(exist_ok=True)
    with out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
