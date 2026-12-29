"""Do initialization costs amortize? Two additional full-layer diagnostics at R=32, not four systems."""
from shared import *
p=next((O/'gpu-longer').glob('2026*'))
w=complete(p)
assert w['status']=='executed' and (w['seed'],w['batch'],w['input_length'],w['output_length'])==(7,8,768,32)
gpu=[int(x['duration_ticks']) for x in table(p/'tokens.csv')]
assert sum(gpu)==w['timing']['simulated_ticks'] and gpu[:16]==[int(x['duration_ticks']) for x in table(C/'gpu-only/tokens.csv')]
pref=w['timing']['start_tick']
rows=[];report=[]
for name,base in [('AC-frozen',F/'v2/fixed-idle'),('AC-per-call',F/'v2/feedback-idle')]:
    m=read(base/'manifest.json');q=complete(base)
    assert m['return_workload']['peer_count']==0 and m['token_input']=='pinned GPU reference trace'
    assert q['prefill_ticks']==pref and q['feedback']['gpu_switch_calls']==0
    seq=[int(x['duration_ticks']) for x in table(base/'tokens.csv')]
    assert len(seq)==32 and sum(seq)==q['timing']['simulated_ticks']
    init=q['init_ticks'];cross=None;stable=None
    for i in range(1,33):
        gpu_req=pref+sum(gpu[:i])
        req=pref+init+sum(seq[:i])
        if cross is None and req<=gpu_req:cross=i
        if req<=gpu_req and stable is None:stable=i
        elif req>gpu_req:stable=None
        rows.append(dict(system=name,r=i,GPU_prefill_ms=pref/MS,init_ms=init/MS,GPU_decode_ms=sum(gpu[:i])/MS,PIM_decode_ms=sum(seq[:i])/MS,
            GPU_request_ms=gpu_req/MS,PIM_request_ms=req/MS,request_speedup=gpu_req/req,decode_speedup=sum(gpu[:i])/sum(seq[:i]),
            net_saving_us=(gpu_req-req)/US))
    report.append(dict(system=name,first_observed_break_even=cross,last_stable_through_32_from=stable,
                       request_speedup_16=rows[-17]['request_speedup'],request_speedup_32=rows[-1]['request_speedup'],
                       caveat='GPU reference history pinned on PIM. No switching. Native HBM2 + GPU architecture. Not a free-running four-way test.'))
write('horizontal-idle-32.csv',rows)
dump('horizontal-idle-32.json',report)
print(report);receipt('payback')
