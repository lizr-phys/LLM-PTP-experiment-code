"""Real full-head AS->softmax->AV chain with KV boundary updates.

Diagnostic: GPT2 12-head geometry, one decoder attention block. This is NOT
a full 12-layer LLM run or a measurement of paper hardware.
"""
import argparse,json,math,site,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from paise.backend import Gem5Backend
from paise.hardware import Hardware
from paise.layout import Layout,ColumnSequentialLayout

parser=argparse.ArgumentParser()
parser.add_argument("--hardware",default="configs/hardware/baseline.json")
parser.add_argument("--batch-size",type=int,choices=[1,4],default=1)
parser.add_argument("--seed",type=int,default=7)
args=parser.parse_args()
hw=Hardware(ROOT/args.hardware);backend=Gem5Backend(hw,ROOT)
heads=12;dimension=64;maximum=1024;matrices=args.batch_size*heads
rng=np.random.default_rng(args.seed)
k=np.zeros((matrices,maximum,dimension),np.float16)
v=np.zeros_like(k)
k[:,:3,:]=rng.integers(-4,5,(matrices,3,dimension)).astype(np.float16)/128
v[:,:3,:]=rng.integers(-4,5,(matrices,3,dimension)).astype(np.float16)/64
kl=Layout(matrices,maximum,dimension,64,4)
vl=ColumnSequentialLayout(matrices,dimension,maximum,64,1)
kl.pack(k);vl.pack(v.transpose(0,2,1))
loads={};steps=[];max_as=0.;max_av=0.
for name,layout in [("K",kl),("V",vl)]:
    begin=backend.now();cycles=backend.load(name,layout)
    loads[name]=dict(cycles=cycles,ticks=backend.now()-begin,
                     physical_shape=[layout.physical_rows,layout.physical_cols])
    print("PAPER_ATTENTION_PROGRESS loaded",name,flush=True)

def update(name,layout,position,values):
    words,masks,payload=(layout.k_update(position,values) if name=="K" else
                         layout.v_update(position,values))
    partial=sum(m!=65535 for m in masks)
    prep=hw.dla(values.nbytes,values.size,len(payload)*2)
    backend.elapse(prep.upper_ticks)
    merge=hw.cost(partial*32,partial*32,partial*64,
                  max(1,math.ceil(partial*16/256)),descriptor=False)
    cycles=backend.update(name,words,masks,payload,merge.upper_ticks)
    if name=="V":assert cycles[3]>0 and cycles[4]>0,"Masked V update missing RMW"
    return dict(cycles=cycles,words=len(words),partial_words=partial)

for position in [2,3,4,15,16,63,64]:
    changes={}
    if position!=2:
        newk=rng.integers(-4,5,(matrices,dimension)).astype(np.float16)/128
        newv=rng.integers(-4,5,(matrices,dimension)).astype(np.float16)/64
        changes["K"]=update("K",kl,position,newk);k[:,position,:]=newk
        changes["V"]=update("V",vl,position,newv);v[:,position,:]=newv
    q=rng.integers(-4,5,(matrices,dimension)).astype(np.float16)/8
    raw,as_cycles=backend.run("K",kl.inputs(q))
    score=kl.reduce(raw,position+1)
    reference=np.einsum("mrd,md->mr",k[:,:position+1].astype(np.float32),q.astype(np.float32))
    as_error=float(np.max(np.abs(score.astype(np.float32)-reference)))
    assert as_error<=.001,(position,as_error)
    z=score.astype(np.float32)/math.sqrt(dimension)
    z-=z.max(axis=1,keepdims=True);prob=np.exp(z);prob=(prob/prob.sum(axis=1,keepdims=True)).astype(np.float16)
    query=np.zeros((matrices,maximum),np.float16);query[:,:position+1]=prob
    raw,av_cycles=backend.run("V",vl.inputs(query));output=vl.reduce(raw)
    reference=np.einsum("ms,msd->md",prob.astype(np.float32),v[:,:position+1].astype(np.float32))
    av_error=float(np.max(np.abs(output.astype(np.float32)-reference)))
    assert av_error<=.001 and np.count_nonzero(output)>0,(position,av_error)
    assert np.array_equal(kl.unpack(),k) and np.array_equal(vl.unpack(),v.transpose(0,2,1))
    max_as=max(max_as,as_error);max_av=max(max_av,av_error)
    steps.append(dict(position=position,as_error=as_error,av_error=av_error,
                      as_cycles=as_cycles,av_cycles=av_cycles,updates=changes))
    print("PAPER_ATTENTION_PROGRESS position",position,"errors",as_error,av_error,flush=True)
backend.dump_stats()
result=dict(passed=True,hardware=hw.data["name"],tick_hz=hw.tick_hz,
    pim_cycle_ns=hw.pim_cycle_ns,mapping=hw.pim["mapping"],elapsed_ticks=backend.now(),
    batch=args.batch_size,heads=heads,head_dim=dimension,
    maximum_sequence=maximum,as_layout="interleaving_four",av_layout="column_sequential",
    loads=loads,steps=steps,max_as_error=max_as,max_av_error=max_av,
    nonzero_chain=True,scope="one full-head attention block; not full 12-layer decode",
    paper_hardware_matched=False)
out=Path(__import__("m5").options.outdir).parent/"attention-result.json"
out.write_text(json.dumps(result,indent=2)+"\n")
print("PAISE_PAPER_ATTENTION_RESULT",json.dumps(result),flush=True)
