"""K placement, with native receipts for the prefix, every append and each final reread."""
from pathlib import Path
import numpy as np
import sys, time, hashlib, platform, csv
from probe import ROOT, BASE, LIB, CFG, HW, SPECS, Layout, StudyBackend, sha, save

def run(tag, model, batch, cap, first, end, seed):
    start=time.monotonic()
    spec=SPECS[model]
    assert 0 < first < end <= cap <= spec.max_sequence
    out=BASE/'results'/tag
    out.mkdir()
    assert (HW.pim['channels'],HW.pim['banks_per_channel'],HW.pim['burst_bytes'],HW.gpu['gpu_pim_bandwidth_GBs'])==(64,16,32,512)
    assert HW.tick_hz==1200000000000 and HW.pim['cycle_ticks']==1000
    m=batch*spec.heads
    dim=spec.head_dim
    layout=Layout(m,cap,dim,64,4)
    assert m%4==0 and dim%64==0 and layout.physical_cols==dim*4
    rng=np.random.default_rng(seed)
    prefix=rng.standard_normal((m,first,dim),dtype=np.float32).astype(np.float16)
    new=rng.standard_normal((end-first,m,dim),dtype=np.float32).astype(np.float16)
    for h in range(m):
        layout.image[np.ix_(layout.row_index(h,np.arange(first)),layout.col_index(h,np.arange(dim)))]=prefix[h]
    def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
    files=[LIB,CFG,ROOT/'src/paise/layout.py',ROOT/'src/paise/model.py',ROOT/'src/paise/hardware.py',ROOT/'src/paise/study_backend.py',ROOT/'src/pim/study_memory.h',ROOT/'src/pim/attention_session.cpp',ROOT/'src/pim/tensor_backend.cpp',ROOT/f'configs/models/{model}.json',ROOT/HW.pim['device_ini'],ROOT/HW.pim['system_ini'],Path(__file__).resolve(),BASE/'src/probe.py']
    save(out/'design.json',dict(tag=tag,spec=spec.as_dict(),batch=batch,first=first,end=end,capacity=cap,seed=seed,
        prefix_sha=digest(prefix),appended_sha=digest(new),first512_sha=digest(new[:512]),python=platform.python_version(),
        numpy=np.__version__,tick_hz=HW.tick_hz,pim=HW.pim,gpu=HW.gpu,evidence={str(p.relative_to(ROOT)):sha(p) for p in files}))
    # Logical rows in token order. Every row contains four complete heads, no padding lanes.
    rows=layout.row_index(np.arange(0,m,4)[None,:],np.arange(end)[:,None])
    width=layout.physical_cols//16
    words=(rows[:,:,None]*width+np.arange(width)).reshape(end,-1)
    assert words.shape==(end,m*dim//16) and np.unique(words).size==words.size
    key='0.AS'
    backend=StudyBackend(HW,ROOT,LIB)
    counts=np.zeros((end,64,16),dtype=np.uint32)
    check=np.zeros_like(counts)
    def read(chunk):
        addresses=words[chunk].reshape(-1)
        backend.reset_bank_counts()
        result=backend.read_words(key,addresses)
        receipts=backend.bank_counts()
        assert not receipts[:,:,1].any() and receipts[:,:,0].sum()==len(addresses)
        assert np.array_equal(result,layout.image.view(np.uint16).reshape(-1,16)[addresses])
        return receipts[:,:,0]
    try:
        backend.compact_updates=True
        backend.load(key,layout)
        for t in range(first):
            counts[t]=read(t)
        print('initial read', tag, counts[:first].sum(),flush=True)
        for t in range(first,end):
            ix,masks,payload=layout.k_update(t,new[t-first])
            assert all(mask==65535 for mask in masks) and np.array_equal(ix,words[t])
            backend.reset_bank_counts()
            backend.update(key,ix,masks,payload)
            receipts=backend.bank_counts()
            assert not receipts[:,:,0].any() and receipts[:,:,1].sum()==len(ix)
            counts[t]=receipts[:,:,1]
            if (t+1)%256==0:print('appended',t+1,flush=True)
        for h in range(m):
            data=layout.image[np.ix_(layout.row_index(h,np.arange(end)),layout.col_index(h,np.arange(dim)))]
            assert np.array_equal(data[:first],prefix[h]) and np.array_equal(data[first:],new[:,h])
        for t in range(end):check[t]=read(t)
        assert np.array_equal(check,counts)
        np.savez_compressed(out/'physical.npz',receipts=counts,readback=check)
        stat=dict(status='PASS',unique_words=words.size,initial_reads=first*words.shape[1],updates=end-first,
                  writes=(end-first)*words.shape[1],final_reads=words.size,backend_version=backend.backend_version,wall_s=time.monotonic()-start)
        save(out/'result.json',stat)
        print(tag,stat,flush=True)
    finally:
        backend.close()
if __name__=='__main__': run(*sys.argv[1:3],*map(int,sys.argv[3:]))

