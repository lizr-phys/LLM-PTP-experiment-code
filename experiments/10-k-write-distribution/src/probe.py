"""Physical-bank receipts for fixed-mapping K updates. Run from the PAISE checkout."""
import csv,sys,hashlib,json,time,platform,math
from pathlib import Path
import numpy as np
from paise.model import SPECS
from paise.layout import Layout
from paise.hardware import Hardware
from paise.study_backend import StudyBackend
ROOT=Path.cwd()
BASE=Path(__file__).resolve().parents[1]
LIB=ROOT/'results/scheduling-native-20261123-7pudSb/fast-host-build/libpaise_study.so'
CFG=ROOT/'configs/hardware/gpu_trace_iccd_1000.json'
HW=Hardware(CFG)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2)
def probe(model,batch,cap,first,end,seed):
    tic=time.monotonic()
    spec=SPECS[model]
    assert 0 < first < end <= cap <= spec.max_sequence
    assert (HW.pim['channels'],HW.pim['banks_per_channel'],HW.pim['burst_bytes'],HW.gpu['gpu_pim_bandwidth_GBs'])==(64,16,32,512)
    assert HW.tick_hz==1200000000000 and HW.pim['cycle_ticks']==1000
    name=f'{model}-b{batch}-k{cap}-p{first}-{end}-s{seed}'
    out=BASE/'results'/name
    out.mkdir()
    files=[LIB,CFG,ROOT/'src/paise/layout.py',ROOT/'src/paise/model.py',ROOT/'src/paise/hardware.py',ROOT/'src/paise/study_backend.py',ROOT/'src/pim/study_memory.h',ROOT/'src/pim/attention_session.cpp',ROOT/f'configs/models/{model}.json',ROOT/HW.pim['device_ini'],ROOT/HW.pim['system_ini'],Path(__file__).resolve()]
    rng=np.random.default_rng(seed)
    m=batch*spec.heads
    dim=spec.head_dim
    assert m%4==0 and dim%64==0
    layout=Layout(m,cap,dim,64,4)
    assert layout.physical_cols==dim*4
    # Seed a valid prefix. All other slots remain zero until the selected K update.
    prefix=rng.standard_normal((m,first,dim),dtype=np.float32).astype(np.float16)
    for h in range(m):layout.image[np.ix_(layout.row_index(h,np.arange(first)),layout.col_index(h,np.arange(dim)))]=prefix[h]
    inp=rng.standard_normal((end-first,m,dim),dtype=np.float32).astype(np.float16)
    meta=dict(name=name,spec=spec.as_dict(),batch=batch,first=first,end_exclusive=end,capacity=cap,seed=seed,
              scope='single-layer synthetic K appends only, fixed group-4 layout, resident prefix, no migration or query, zero-based token positions',
              python=platform.python_version(),numpy=np.__version__,tick_hz=HW.tick_hz,pim=HW.pim,gpu=HW.gpu,
              input_sha256=hashlib.sha256(inp.tobytes()).hexdigest(),prefix_sha256=hashlib.sha256(prefix.tobytes()).hexdigest(),
              evidence={str(p.relative_to(ROOT)):sha(p) for p in files})
    save(out/'design.json',meta)
    backend=StudyBackend(HW,ROOT,LIB)
    key='0.AS'
    holds=np.zeros((end-first,64,16,4),np.uint32)
    words_seen=[]
    data_seen=[]
    try:
        backend.compact_updates=True
        backend.load(key,layout)
        with (out/'steps.csv').open('x',newline='') as f:
            wr=csv.writer(f)
            wr.writerow('pos,kv_len,writes,channels,peak_ch,ch_peak_mean,banks,peak_bank,bank_peak_mean,hits,conflicts,cycles,active_ch_ids'.split(','))
            for t,pos in enumerate(range(first,end)):
                words,masks,payload=layout.k_update(pos,inp[t])
                assert len(words)==m*dim//16 and all(mask==65535 for mask in masks)
                backend.reset_bank_counts()
                begin=backend.now()
                receipt=backend.update(key,words,masks,payload)
                elapsed=backend.now()-begin
                c=backend.bank_counts()
                assert elapsed%1000==0 and elapsed>0 and not c[:,:,0].any()
                w=c[:,:,1];ch=w.sum(axis=1)
                assert w.sum()==len(words) and c[:,:,2:].sum()<=w.sum()
                exp=np.bincount((np.arange(m//4)*math.ceil(cap/64)+pos//64)%64,minlength=64)*(dim*4//16)
                assert np.array_equal(ch,exp)
                holds[t]=c
                wr.writerow([pos,pos+1,int(w.sum()),int(np.count_nonzero(ch)),int(ch.max()),float(ch.max()/ch.mean()),int(np.count_nonzero(w)),int(w.max()),float(w.max()/w.mean()),int(c[:,:,2].sum()),int(c[:,:,3].sum()),elapsed//1000,' '.join(map(str,np.flatnonzero(ch)))])
                words_seen.extend(words)
                data_seen.append(np.asarray(payload,dtype=np.uint16).reshape(-1,16))
        # Readbacks take place only after all timed writes.
        assert len(set(words_seen))==len(words_seen)
        packed=np.vstack(data_seen)
        for i in range(0,len(words_seen),4096):
            got=backend.read_words(key,words_seen[i:i+4096])
            assert np.array_equal(got,packed[i:i+4096])
        for h in range(m):
            out_view=layout.image[np.ix_(layout.row_index(h,np.arange(first,end)),layout.col_index(h,np.arange(dim)))]
            assert np.array_equal(inp[:,h,:],out_view)
        np.savez_compressed(out/'bank_counts.npz',counts=holds,fields=np.array(['read','write','open_hit','open_conflict']))
        result=dict(status='pass',writes_read_back=len(words_seen),backend_version=backend.backend_version,steps=end-first,wall_seconds=time.monotonic()-tic,trace_sha256=sha(out/'steps.csv'))
        save(out/'result.json',result)
        print(name,result,flush=True)
    finally:backend.close()
if __name__=='__main__':
    probe(sys.argv[1],*map(int,sys.argv[2:]))
