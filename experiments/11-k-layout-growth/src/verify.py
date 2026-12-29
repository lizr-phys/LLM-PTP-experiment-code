"""Recompute the population CV of valid K words. Every check uses all positions."""
from pathlib import Path
import numpy as np
import csv,json,hashlib
base=Path(__file__).resolve().parents[1]
archive=Path('results/kv-growth-20261223.8yDRtkIE/results/gpt2_small-b8-k1024-p512-1024-s88731')
def obj(p):return json.loads(p.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def cv(a):return a.std(axis=1,ddof=0)/a.mean(axis=1)
def write(p,header,rows):
    import io
    buf=io.StringIO(newline='')
    w=csv.writer(buf)
    w.writerow(header.split())
    w.writerows(rows)
    path=base/'analysis'/p
    expected=buf.getvalue().encode('ascii')
    if path.exists():assert path.read_bytes()==expected
    else:
        with path.open('xb') as fp:fp.write(expected)
counters={};meta={};info={};curves={}
summary=[]
for job in (base/'src/jobs.txt').read_text().splitlines():
    tag,model,*args=job.split()
    batch,cap,first,end,seed=map(int,args)
    assert (base/f'logs/{tag}.exit').read_text().strip()=='0'
    p=base/'results'/tag
    u=meta[tag]=obj(p/'design.json')
    v=obj(p/'result.json')
    assert v['status']=='PASS' and u['spec']['name']==model
    assert [u[k] for k in ['batch','capacity','first','end','seed']]==[batch,cap,first,end,seed]
    assert all(sha(Path(path))==h for path,h in u['evidence'].items())
    with np.load(p/'physical.npz',allow_pickle=False) as data:
        r=data['receipts'].astype(np.int64)
        assert r.shape==(end,64,16) and np.array_equal(r,data['readback'])
    counters[tag]=r
    groups=u['batch']*u['spec']['heads']//4
    stripe=u['spec']['head_dim']*4//16
    assert np.all(r.sum((1,2))==groups*stripe)
    # Independent channel prediction using group spacing and the position block.
    pos=np.arange(end)
    which=(np.arange(groups)[None,:]*((cap+63)//64)+pos[:,None]//64)%64
    forecast=np.zeros((end,64),np.int64)
    np.add.at(forecast,(pos[:,None],which),stripe)
    assert np.array_equal(r.sum(2),forecast)
    lens=np.arange(first,end+1)
    banks=r.cumsum(0)[first-1:]
    ch=banks.sum(2)
    assert np.array_equal(ch.sum(1),lens*groups*stripe)
    a=curves[tag]=cv(ch)
    b=cv(banks.reshape(len(lens),-1))
    assert np.allclose(a, np.sqrt(64*((ch**2).sum(1))/(ch.sum(1)**2)-1), atol=1e-12)
    write(tag+'-curve.csv','length words min_ch mean_ch max_ch channel_cv bank_cv channels_used',
          zip(lens,ch.sum(1),ch.min(1),ch.mean(1),ch.max(1),a,b,(ch>0).sum(1),strict=True))
    write(tag+'-channels.csv','length '+' '.join('ch'+str(i) for i in range(64)),np.column_stack([lens,ch]))
    for j,s in enumerate(lens):
        if s%64==0:
            nn,cc=np.unique(ch[j],return_counts=True)
            summary.append([tag,s,round(float(a[j]),9),round(float(b[j]),9),' '.join(f'{n}x{k}' for n,k in zip(cc,nn))])
    info[tag]=dict(first=float(a[0]),last=float(a[-1]),max_cv=float(a.max()),max_length=int(lens[a.argmax()]),
        exactly_balanced_lengths=lens[np.ptp(ch,axis=1)==0].tolist(),updates=int(end-first),
        readback_words=int(v['final_reads']),initial_words=int(v['initial_reads']),writes=int(v['writes']))
x,y=meta['L1536'],meta['L1024']
for k in ('prefix_sha','first512_sha','gpu','pim','spec','seed','batch','first'):
    assert x[k]==y[k],k
assert not np.array_equal(counters['L1536'][:1024],counters['L1024'])
assert np.array_equal(counters['L1536'],counters['Lrepeat'])
assert x['prefix_sha']!=meta['Lrepeat']['prefix_sha'] and x['appended_sha']!=meta['Lrepeat']['appended_sha']
# 384 vs 256 words: compare normalized loads exactly on integer counts.
assert np.array_equal(2*counters['G1024'].sum(2),3*counters['L1024'].sum(2))
err=float(np.max(abs(curves['G1024']-curves['L1024'])))
assert err<1e-14
print('matched profile integer cross-products equal; max float difference',err)
prior=obj(archive/'design.json')
assert prior['prefix_sha256']==meta['G1024']['prefix_sha'] and prior['input_sha256']==meta['G1024']['appended_sha']
with np.load(archive/'bank_counts.npz',allow_pickle=False) as previous:
    assert np.array_equal(counters['G1024'][512:],previous['counts'][:,:,:,1])
for name in ['src/paise/layout.py','results/scheduling-native-20261123-7pudSb/fast-host-build/libpaise_study.so']:
    assert prior['evidence'][name]==x['evidence'][name]
for s in range(512,1537):
    complete,rem=divmod(s,512)
    filled,partial=divmod(rem,64)
    values=complete*64+np.clip(rem-64*np.arange(8),0,64)
    assert abs(curves['L1536'][s-512]-values.std()/values.mean())<1e-12
write('checkpoints.csv','case length channel_cv bank_cv channels_x_words',summary)
report=dict(status='PASS',units='32-byte K words; population CV across 64 channels or 1024 banks',
    tests=['native prefix read + per-append receipt vs final read of each position','channel mapping all positions','same-input capacity pair','different seed equal distribution','original GPT native append counts','independent 8-group model all lengths'],
    prior_files={str(p):sha(p) for p in [archive/'design.json',archive/'bank_counts.npz']},runs=info)
(base/'analysis/validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(info))
print('PASS')

