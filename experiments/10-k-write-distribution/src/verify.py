"""Validate native step receipts, match the 12-layer fixed-K anchor and export the figure data."""
from pathlib import Path
import numpy as np
import csv,json,hashlib,math
from statistics import mean
base=Path(__file__).resolve().parents[1]
root=Path.cwd()
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (base/'analysis'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[];blocks=[];traces={};digests={};maps={};cycles={}
for line in (base/'src/jobs.txt').read_text().splitlines():
    tag,model,*pars=line.split()
    batch,k,first,end,seed=map(int,pars)
    assert (base/'logs'/f'{tag}.exit').read_text().strip()=='0'
    n=end-first
    d=base/'results'/f'{model}-b{batch}-k{k}-p{first}-{end}-s{seed}'
    meta=read(d/'design.json');result=read(d/'result.json')
    assert result['status']=='pass' and result['steps']==n and result['trace_sha256']==sha(d/'steps.csv')
    assert meta['first']==first and meta['capacity']==k and meta['batch']==batch
    for filename,digest in meta['evidence'].items():
        p=Path(filename)
        if p.name=='probe.py':p=base/'src'/p.name
        assert sha(p)==digest,p
    rows=csvrows(d/'steps.csv')
    assert len(rows)==n and [int(t['pos']) for t in rows]==list(range(first,end))
    r=np.load(d/'bank_counts.npz')['counts']
    assert r.shape==(n,64,16,4) and not r[:,:,:,0].any()
    w=r[:,:,:,1];counts=w.sum(axis=2);maps[tag]=counts;traces[tag]=rows
    pre=meta['spec'];total=batch*pre['hidden']//16
    assert np.all(counts.sum(axis=1)==total) and result['writes_read_back']==n*total
    assert np.all(r[:,:,:,2:].sum(axis=(1,2,3))<=total)
    active=(counts>0).sum(axis=1);peak=counts.max(axis=1)
    rng=np.random.default_rng(seed)
    shape=(batch*pre['heads'],pre['head_dim'])
    def make(n):
        values=rng.standard_normal((n,*shape),dtype=np.float32).astype(np.float16)
        return hashlib.sha256(values.tobytes()).hexdigest(),hashlib.sha256(values[:448].tobytes()).hexdigest()
    prefix=rng.standard_normal((shape[0],first,shape[1]),dtype=np.float32).astype(np.float16)
    assert hashlib.sha256(prefix.tobytes()).hexdigest()==meta['prefix_sha256']
    digest,common=make(n);assert digest==meta['input_sha256'];digests[tag]=(meta['prefix_sha256'],common)
    for t,row in enumerate(rows):
        for key,value in [('channels',active[t]),('writes',total),('peak_ch',peak[t]),('banks',np.count_nonzero(w[t])),('peak_bank',w[t].max()),('hits',r[t,:,:,2].sum()),('conflicts',r[t,:,:,3].sum())]:
            assert int(row[key])==value
        assert list(map(int,row['active_ch_ids'].split()))==list(np.flatnonzero(counts[t]))
        assert math.isclose(float(row['ch_peak_mean']),float(peak[t])*64/total)
    switches=np.flatnonzero(np.any(counts[1:]!=counts[:-1],axis=1))+1
    assert list(switches+first)==list(range(first+64,end,64))
    assert np.ptp(active)==np.ptp(peak)==0
    c=[int(t['cycles']) for t in rows];cycles[tag]=c
    assert min(c)>0
    for start in range(0,n,64):
        sub=counts[start:start+64]
        assert np.all(sub==sub[0])
        blocks.append(dict(tag=tag,first=first+start,last=first+start+len(sub)-1,
            **{f'ch{ch}':int(sub[0,ch]) for ch in range(64)}))
    summary.append(dict(tag=tag,model=model,batch=batch,capacity=k,first=first,last=end-1,seed=seed,steps=n,
        writes=total,active_ch=int(active[0]),peak_ch=int(peak[0]),peak_to_mean=float(peak[0])*64/total,
        active_banks_min=int(np.count_nonzero(w,axis=(1,2)).min()),active_banks_max=int(np.count_nonzero(w,axis=(1,2)).max()),
        switches=len(switches),prefix64_mean_cycles=mean(c[:64]),last64_mean_cycles=mean(c[-64:]),
        min_cycles=min(c),mean_cycles=mean(c),p99_cycles=sorted(c)[math.ceil(.99*n)-1],max_cycles=max(c),readback_words=n*total))
assert digests['g8K15']==digests['g8K961']==digests['g8']
assert digests['l4']==digests['l4K32short']
assert digests['g8']!=digests['g8R'] and traces['g8']==traces['g8R']
assert np.array_equal(maps['g8'][:448],maps['g8K961'])
assert np.array_equal(maps['g8'],maps['g4']*2)
# Two position ranges are 1024 positions apart, i.e., 16 blocks of 64.
assert np.array_equal(maps['l4K32'],np.roll(maps['l4K32short'],(1536-512)//64,axis=1))
# Separate, existing end-to-end check. Only compare matching physical counts.
fix=root/'results/reproduction-active-output-20261117/joint-prefix-no-c-s768-o16'
full=root/'results/ablation-reviewer-atu-only-20261119/v2/runtime/results/controlled-platform-20261126.Sn2p8A/llm-ptp'
anchor={};files={}
for label,d in [('fixed',fix),('remapped',full)]:
    for f in ['key-bank-events.csv','manifest.json','execution.json','key-remap-validation.json']:files[str((d/f).relative_to(root))]=sha(d/f)
    assert read(d/'execution.json')['exit_code']==0
    work=read(d/'manifest.json')['workload']
    assert [work[k] for k in ['model','batch','input_length','output_length','kv_capacity']]==['gpt2_small',8,768,16,1024]
    z=[r for r in csvrows(d/'key-bank-events.csv') if r['phase']=='foreground_k']
    assert [(int(r['step']),int(r['layer'])) for r in z]==[(t,l) for t in range(16) for l in range(12)]
    for r in z:
        step=int(r['step']);migrated=(label=='remapped' and step>=4)
        ref=traces['g8'][767+step-512]
        assert int(r['active'])==int(migrated) and int(r['writes'])==int(ref['writes']) and not int(r['reads'])
        assert int(r['peak_channel'])==(48 if migrated else int(ref['peak_ch']))
    anchor[label]=z
assert anchor['fixed'][:48]==anchor['remapped'][:48]
write('cases.csv',summary);write('channels.csv',blocks)
report=dict(steps=sum(t['steps'] for t in summary),readback_words=sum(t['readback_words'] for t in summary),pairs_960_961_identical_input=True,
    seeds_g8_identical_receipts=True,payload_hashes_prefix_and_448=digests,archive_12layers_verified_per_arm=192,
    fixed_peak_matches=192,remapped_post_switch_matches=144,archived_sources=files,matched448_update_cycles={t:mean(cycles[t][:448]) for t in ('g8','g8K15','g8K961')})
(base/'analysis/validated.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS',report['steps'],report['readback_words'])
