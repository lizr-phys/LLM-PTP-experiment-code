"""Check compact Llama attention on each of the 32 decoder-layer fixtures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from admission import HARDWARE, Hardware, NAMES, SPECS, choose, layout_for, paise_reference, read_profiles
from paise.ablation_reviewer import packed_attention
from paise.model import softmax


def fixture(rng,shape):
    return (rng.standard_normal(shape,dtype=np.float32)*.125).astype(np.float16)


def layout_key(lay,k,last):
    heads=lay.matrices
    dim=lay.cols
    dense=np.zeros((heads,lay.rows,dim),np.float16)
    dense[:,:last]=k[:,:,:last].reshape(heads,last,dim)
    lay.pack(dense)
    delta=k[:,:,last].reshape(heads,dim)
    _,masks,_=lay.k_update(last,delta)
    if sum(int(m).bit_count() for m in masks)!=delta.size:
        raise ValueError("The AS layout did not write all logical key lanes")


def layout_value(lay,v,last):
    heads=lay.matrices
    dim=lay.rows
    dense=np.zeros((heads,dim,lay.cols),np.float16)
    dense[:,:,:last]=v[:,:,:last].reshape(heads,last,dim).transpose(0,2,1)
    lay.pack(dense)
    delta=v[:,:,last].reshape(heads,dim)
    _,masks,_=lay.v_update(last,delta)
    if sum(int(m).bit_count() for m in masks)!=delta.size:
        raise ValueError("The AV layout did not write all logical value lanes")


def test_layer(hw,spec,batch,context,layer,seed,caps,nks,reference):
    rng=np.random.default_rng(np.random.SeedSequence([seed,layer,context]))
    shape=batch,spec.heads,context,spec.head_dim
    k=fixture(rng,shape)
    v=fixture(rng,shape)
    q=fixture(rng,(batch,spec.heads,1,spec.head_dim))
    last=context-1
    fp32_as=np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),q.astype(np.float32),optimize=True)
    base=q[:,:,0].reshape(batch*spec.heads,spec.head_dim)
    if layer<nks[0]:
        layout=layout_for("AS",spec,hw,batch,caps[0])
        layout_key(layout,k,last)
        as_new=packed_attention(layout,layout.inputs(base),context).reshape(fp32_as.shape)
        del layout
    else:
        as_new=fp32_as.astype(np.float16)

    ca,outer=reference
    if layer<outer:
        layout=layout_for("AS",spec,hw,batch,ca)
        layout_key(layout,k,last)
        as_wide=packed_attention(layout,layout.inputs(base),context).reshape(fp32_as.shape)
        del layout
    else:
        as_wide=fp32_as.astype(np.float16)
    if not np.allclose(as_new,fp32_as,atol=.004,rtol=.02):
        raise ValueError(f"AS numerical reference disagrees at layer {layer}")
    if layer<min(outer,nks[0]) and not np.array_equal(as_new.view(np.uint16),as_wide.view(np.uint16)):
        raise ValueError(f"Changing the physical capacity changed old AS precision at layer {layer}")

    shape_p=1,1,1,context
    probs=softmax((as_new.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16),
                  np.ones(shape_p,dtype=bool))
    p_wide=softmax((as_wide.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16),
                   np.ones(shape_p,dtype=bool))
    if not np.allclose(probs.sum(-1,dtype=np.float32),1.,atol=.002):
        raise ValueError("Softmax changed normalization")
    fp32_av=np.einsum("bhts,bhsd->bhtd",p_wide.astype(np.float32),v.astype(np.float32),optimize=True)
    if layer<nks[1]:
        layout=layout_for("AV",spec,hw,batch,caps[1])
        layout_value(layout,v,last)
        p=np.zeros((batch*spec.heads,caps[1]),dtype=np.float16)
        p[:,:context]=probs[:,:,0,:].reshape(batch*spec.heads,context)
        av_new=packed_attention(layout,layout.inputs(p),None).reshape(fp32_av.shape)
    else:
        av_new=np.einsum("bhts,bhsd->bhtd",probs.astype(np.float32),v.astype(np.float32),
                         optimize=True).astype(np.float16)
    if not np.allclose(av_new,fp32_av,atol=.004,rtol=.02):
        raise ValueError(f"AV numerical reference disagrees at layer {layer}")
    return dict(seed=seed,context=context,layer=layer,
                as_path_pim=layer<nks[0],wide_as_pim=layer<outer,av_path_pim=layer<nks[1],
                as_error=float(np.max(np.abs(as_new.astype(np.float32)-fp32_as))),
                av_error=float(np.max(np.abs(av_new.astype(np.float32)-fp32_av))),
                valid=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profiles",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--seed",type=int,nargs="+",required=True)
    ap.add_argument("--at",type=int,nargs="+",default=[1024,1055])
    args=ap.parse_args()
    spec=SPECS["llama2_7b"]
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    batch,context,budget=8,1024,32
    tiers=read_profiles(args.profiles)[spec.name,batch,context]
    cap=max(tiers)
    wide,_=paise_reference(tiers[cap],hw,spec,batch,context,cap)
    policy=choose(tiers,context,budget,spec.layers,hw.pim["data_rows"],True,guard=.02,growth=True)
    if wide.counts[1] or policy.used_rows()>hw.pim["data_rows"]:
        raise ValueError("This two-route test needs wide AV on GPU and a feasible candidate")
    caps=tuple(p.capacity for p in policy.profiles)
    if any(c<context or c>min(caps) for c in args.at):
        raise ValueError("The chosen compact layout cannot represent the probe")
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for seed in args.seed:
        for c in args.at:
            completed=0
            with (args.output/f"layer-{seed}-{c}.csv").open("x",newline="") as stream:
                write=None
                for layer in range(spec.layers):
                    row=test_layer(hw,spec,batch,c,layer,seed,caps,policy.counts,(cap,wide.counts[0]))
                    if write is None:
                        write=csv.DictWriter(stream,fieldnames=list(row))
                        write.writeheader()
                    write.writerow(row)
                    stream.flush()
                    completed+=1
                    rows.append(row)
                    if completed%8==0:
                        print(f"CHECK Llama2 B8 C{c} seed={seed}: {completed}/{spec.layers}",flush=True)
    result=dict(status="passed",scope="All-layer packed arithmetic with matched logical Q/K/V. No performance timing.",
                specs=spec.as_dict(),batch=batch,seeds=args.seed,contexts=args.at,
                coverage=len(rows),layers=spec.layers,as_capacity=caps[0],av_capacity=caps[1],
                candidate_pim_counts=policy.counts,wide_pim_counts=wide.counts,rows_per_plan=policy.used_rows(),
                max_as_error=max(r["as_error"] for r in rows),max_av_error=max(r["av_error"] for r in rows))
    (args.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
