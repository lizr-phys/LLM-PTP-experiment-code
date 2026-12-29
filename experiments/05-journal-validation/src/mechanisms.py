"""A: budget audit on native K layout. C: causal detection on archived, matched foreground writes."""
from shared import *
sys.path.insert(0,str(T/'src'))
import numpy as np
from paise.hardware import Hardware
from paise.layout import Layout
from paise.atu_pipeline import AtuRequestPipeline
from paise.c_key_migration import key_slots
FULL=C/'llm-ptp'
FIX=O/'joint-prefix-no-c-s768-o16'
def study_a(layout):
    meta=read(FULL/'manifest.json')['workload']
    hw=Hardware(src(T/meta['hardware']))
    params=meta['atu_parameters']
    costs={k:v for k,v in events(FULL).items() if k[1]>=0}
    data=np.zeros((96,64),np.float16)
    words,_,_=layout.k_update(768,data)
    rows=[]
    assert len(words)==384
    for kib in (4,8,16,32,64):
        for latency in (1,2,4,8):
            for ports in (1,2,4):
                q=dict(params,grain_bytes=kib*1024,lookup_latency_cycles=latency,lookup_ports=ports)
                a=AtuRequestPipeline(hw,q)
                install=a.install_cost([layout]*12)
                k=a.update_cost(words,data)
                query=a.input_cost(layout,64)
                total_grains=len({int(w)//(kib*1024//32) for w in words})
                rounded=math.ceil(k.upper_ticks/a.cycle_ticks)*a.cycle_ticks
                if q==params:
                    assert all(x['kv.k.index']==rounded for x in costs.values()) and len(costs)==192
                    stages=[x for x in table(FULL/'operators.csv') if x['name'] in ('atu.table_install','c.shadow_table')]
                    assert len(stages)==2 and all(int(x['write_bytes'])==install.write_bytes and int(x['duration_ticks'])==install.upper_ticks for x in stages)
                    assert install.write_bytes==288*1024
                rows.append(dict(grain_KiB=kib,lookup_cycles=latency,ports=ports,nominal=int(q==params),untiled_K_MiB=12*layout.physical_bytes/2**20,
                    single_table_KiB=install.write_bytes/1024,active_shadow_KiB=2*install.write_bytes/1024,
                    dual_32GiB_coverage_MiB=2*(32*2**30//(kib*1024))*q['entry_bytes']/2**20,
                    dual_install_us=2*install.upper_ticks/US,K_command_unique_grains=total_grains,
                    K_prepare_ns=rounded*1000/US,logical_GBps=data.nbytes*US/(1000*rounded),
                    Q_prepare_ns=math.ceil(query.upper_ticks/a.cycle_ticks)*a.cycle_ticks*1000/US,clock_ghz=hw.gpu_hz/1e9))
    write('A-parameter-sweep.csv',rows)
    print('A nominal',next(r for r in rows if r['nominal']))
    return rows
def congestion(xs):
    total=sum(int(q['writes']) for q in xs)
    assert total>0
    return (sum(int(q['peak_channel']) for q in xs)*64/total,sum(int(q['row_conflicts']) for q in xs)/total)
class Gate:
    """Observe only the completed write counters of one step, then issue at most one request."""
    def __init__(self,skew=2,conflict=.5,sustain=4):
        self.skew=skew;self.conflict=conflict;self.sustain=sustain
        self.count=0;self.requested=None;self.t=0
    def update(self,ratio,conflicts):
        self.t+=1
        self.count=self.count+1 if ratio>=self.skew and conflicts>=self.conflict else 0
        if self.requested is None and self.count>=self.sustain:self.requested=self.t
        return self.requested
def apply_gate(seq,*args):
    g=Gate(*args)
    for x in seq:g.update(*x)
    return g.requested
def study_c(layout):
    path=[];summ=[];seqs=[];times=[];banks=[]
    for name,p in [('fixed',FIX),('migrate',FULL)]:
        q=complete(p)['timing']; assert q['tick_hz']==HZ
        duration=[int(x['duration_ticks']) for x in table(p/'tokens.csv')]
        assert len(duration)==16 and sum(duration)==q['simulated_ticks']
        kv=events(p)
        raw=[r for r in table(p/'key-bank-events.csv') if r['phase']=='foreground_k']
        assert [(int(r['step']),int(r['layer'])) for r in raw]==[(t,l) for t in range(16) for l in range(12)]
        seq=[];post=[]
        for t in range(16):
            xs=raw[t*12:t*12+12]
            assert all(int(x['active'])==int(t>=4 and p==FULL) for x in xs)
            ratios=congestion(xs);seq.append(ratios)
            device=[(kv[t,l]['kv.k.wait']+kv[t,l]['kv.k.write'])/US for l in range(12)]
            if t>=4:post.extend(device)
            path.append(dict(arm=name,step=t+1,active=xs[0]['active'],step_us=duration[t]/US,
                    peak_over_mean=ratios[0],conflicts_per_write=ratios[1],mean_K_service_us=statistics.mean(device),
                    peak_K_service_us=max(device)))
        banks.append(raw);seqs.append(seq);times.append(duration)
        summ.append(dict(arm=name,post_n=len(post),post_service_p99_us=quantile(post,.99),post_mean_peak_over_mean=statistics.mean(x[0] for x in seq[4:]),
            post_conflicts_per_write=statistics.mean(x[1] for x in seq[4:]),peak_step_us=max(duration)/US,
            decode_ms=sum(duration)/MS,init_plus_prefill_ms=q['start_tick']/MS,request_ms=q['end_tick']/MS))
    assert banks[0][:48]==banks[1][:48]
    shadow=read(FULL/'key-remap-validation.json')
    assert shadow['commit_after_step']==3 and shadow['verified_layers']==12
    tests=[([(1,.9)]*16,None),([(16,.1)]*16,None),([(16,.9)]*3+[(1,.2)]*13,None),([(2,.5)]*4,4),([(1,0)]*2+[(4,.75)]*8,6)]
    for seq,target in tests:assert apply_gate(seq)==target
    assert apply_gate(seqs[0])==4
    grid=[]
    for r in (2,4,8,16,20):
        for h in (.25,.5,.75,.9):
            for w in (1,2,4,8):
                at=apply_gate(seqs[0],r,h,w)
                matched='fixed' if at is None else 'migrate' if at==4 else 'unobserved_timing'
                grid.append(dict(skew_cut=r,conflict_cut=h,sustain_steps=w,decision_after_step=at,
                    observed_branch=matched,archived_decode_before_detector_ms=None if matched=='unobserved_timing' else summ[int(matched=='migrate')]['decode_ms']))
    valid=[]
    for c in (128,256,512,768,800,896,960):
        for steps in (16,32,64,128,256):
            try:slot,_,_=key_slots(layout,c,steps);ok=True;why=''
            except ValueError as e:ok=False;why=str(e)
            valid.append(dict(B=8,C=c,R=steps,capacity=1024,fits=int(c+steps-1<=1024),single_block_C_legal=int(ok),reason=why))
    delta=(sum(times[0])-sum(times[1]))/US
    delta_req=(summ[0]['request_ms']-summ[1]['request_ms'])*1000
    audit=dict(native_counter_rows_equal_first_4=48,prefix_step_delta_us=[(x-y)/US for x,y in zip(*times)][:4],
        detector_test_count=len(tests),default_request_after_step=apply_gate(seqs[0]),decision_branches=dict(Counter(x['observed_branch'] for x in grid)),
        overlapping_copy_us=shadow['hidden_ticks']/US,exposed_copy_us=shadow['exposed_ticks']/US,
        decode_budget_us=delta,request_budget_us=delta_req,decode_drop_pct=pct(*[q['decode_ms'] for q in summ]),post_service_p99_drop_pct=pct(*[q['post_service_p99_us'] for q in summ]),
        caveat='Post-hoc trigger on observed counters. Publication and copy were scheduled in the native run. No unobserved switching times or free controller are claimed.')
    print('C',summ,audit)
    write('C-by-step.csv',path);write('C-costs.csv',summ);write('C-detector-grid.csv',grid)
    write('C-admission.csv',valid);dump('C-validation.json',audit)
if __name__=='__main__':
    for n in ['atu_pipeline','layout','c_key_migration','hardware']:src(T/'src/paise'/(n+'.py'))
    layout=Layout(96,1024,64,64,4)
    study_a(layout)
    study_c(layout)
    receipt('AC')
