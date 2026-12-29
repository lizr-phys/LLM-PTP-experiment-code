"""Validate the B controls using completed observations, and distinguish replays from timing evidence."""
from horizontal import hw,planner,r
from shared import *
from paise.r2c2_feedback import EMAFeedback
import numpy as np
NEW=U/'results'
PAIRS={0:(F/'v2/fixed-idle',F/'v2/feedback-idle'),4:(F/'v2/fixed-loaded',F/'v2/feedback-loaded'),
       8:(NEW/'B0-8-16',NEW/'B3-8-16'),16:(F/'stress16/fixed-loaded',F/'stress16/feedback-loaded')}
ALG=NEW/'B1-16-16'
def load(p,n,arm):
    m=read(p/'manifest.json');w=m['workload'];z=complete(p);t=z['timing']
    a=m['return_workload']
    assert a['peer_count']==n and (not n or n*a['bytes_per_peer']==8*2**30)
    assert (w['model'],w['batch'],w['input_length'],w['seed'])==('gpt2_small',8,768,7)
    assert (m['frontend'],m['key_layout'],m['copy_overlap'],m['key_copy_policy'])==('atu_forward','migrate','gpu-tail','fill-idle')
    assert m['token_input']=='pinned GPU reference trace'
    assert m['feedback']==dict(rule={'B0':'static','B1':'algorithm1_subtract','B3':'resident_scoped_subtract'}[arm],window=8,smoothing=.8)
    assert t['start_tick']==67369069000 and t['tick_hz']==HZ
    tok=[int(row['duration_ticks']) for row in table(p/'tokens.csv')]
    assert sum(tok)==t['simulated_ticks']==read(p/'return-link.json')['decode_ticks']
    assert len(tok)==(32 if n<8 else 16)
    v=events(p)
    rows=[] if arm=='B0' else table(p/'feedback.csv')
    assert not rows or len(rows)==len(tok)*12
    return tok,v,rows,z
def audit_native(p,n,arm,logs):
    tok,v,rows,z=load(p,n,arm)
    if rows:
        states=[EMAFeedback(.8,8) for _ in range(12)]
        gpu=[0]*12
        for i,x in enumerate(rows):
            t,l=divmod(i,12)
            assert (int(x['token']),int(x['layer']))==(t,l)
            s=states[l];events=v[t,l]
            pred=int(x['predicted_pim_ticks']);inc=float(x['static_incentive_ticks'])
            assert (pred,inc)==((9950696,9326222976) if arm=='B1' else (8963696,4420583))
            assert math.isclose(float(x['eta_before']),s.eta)
            score=inc-(s.eta-1)*pred
            assert math.isclose(score,float(x['corrected_incentive_ticks']),abs_tol=1.e-5)
            probe=arm=='B3' and score<=0 and gpu[l]>=8
            assert int(x.get('forced_probe',0))==int(probe)
            if score>0 or probe:
                mirror=sum(j for k,j in events.items() if k.startswith('kv.k.'))
                obs=pathcost(events,'AS')-(0 if arm=='B1' else mirror)
                assert mirror==int(x['resident_mirror_ticks'])
                assert x['resource']=='pim' and int(x['observed_pim_ticks'])==obs,(n,arm,obs,x,events)
                s.observe(obs,pred);gpu[l]=0
            else:
                assert x['resource']=='gpu' and not x['observed_pim_ticks']
                gf=planner.prefix.gpu_scores(hw,r.SPECS['gpt2_small'],8,768+t).upper_ticks
                assert gf==events['attention_scores'],(gf,events)
                gpu[l]+=1
            assert math.isclose(float(x['eta_after']),s.eta) and int(x['updates'])==s.updates
    for end in ([16,32] if len(tok)>16 else [16]):
        f=rows[:end*12]
        switches=[x for x in f if x['resource']=='gpu']
        scheduler=sum(j for (t,l),y in v.items() if t<end for k,j in y.items() if k.endswith(('.placement','.feedback')))
        contention=sum(x['as.return_contention'] for (t,l),x in v.items() if t<end)
        logs.append(dict(arm=arm,peers=n,steps=end,origin='new' if p.is_relative_to(U) else 'archive',original_run_steps=len(tok),
            decode_ms=sum(tok[:end])/MS,request_ms=(sum(tok[:end])+z['timing']['start_tick'])/MS,scheduler_us=scheduler/US,return_contention_ms=contention/MS,
            first_AS_GPU_step=int(switches[0]['token'])+1 if switches else None,AS_GPU_calls=len(switches),
            forced_probes=sum(int(x.get('forced_probe',0)) for x in f),
            n_updates=sum(int(x['updates']) for x in f[-12:]) if f else 0,
            peak_eta_before=max((float(x['eta_before']) for x in f),default=None),
            max_step_us=max(tok[:end])/US))
    return tok,v,rows
def replay(n,base,modes):
    tok,v,_=base
    for name,pred,inc,mirror in [('B1',9950696,9326222976,True),('per_call_including_K',9950696,13384279-9950696,True),('B2',8963696,4420583,False)]:
        etas=[];scores=[];first=[]
        for layer in range(12):
            s=EMAFeedback(.8,8)
            for t in range(16):
                y=v[t,layer]
                val=pathcost(y,'AS')-int(not mirror)*sum(x for k,x in y.items() if k.startswith('kv.k.'))
                etas.append(s.eta);score=inc-(s.eta-1)*pred;scores.append(score)
                if score<=0:
                    first.append(t+1);break
                s.observe(val,pred)
        modes.append(dict(peers=n,arm=name,predicted_PIM_ticks=pred,static_incentive_ticks=inc,
            eta_for_GPU=1+inc/pred,peak_eta_before=max(etas),minimum_score_ticks=min(scores),
            layers_reaching_GPU=len(first),earliest_step=min(first,default=None),label='per_layer_frozen_trace_until_first_switch'))
def isolate(n,online,details):
    # The first eight completed PIM samples are required to update eta.
    # A probe then needs eight GPU calls. At horizon 16, B2 and B3 agree by construction.
    tok,v,rows=online
    assert not any(int(x['forced_probe']) for x in rows[:192])
    first=next((int(x['token'])+1 for x in rows if int(x['forced_probe'])),None)
    delta=0;changed=0;probes=0
    for l in range(12):
        frozen=False
        for t in range(len(tok)):
            x=rows[t*12+l]
            if float(x['corrected_incentive_ticks'])<=0:frozen=True
            if frozen and x['resource']=='pim':
                changed+=1;probes+=int(x['forced_probe'])
                gpu=planner.prefix.gpu_scores(hw,r.SPECS['gpt2_small'],8,768+t).upper_ticks
                delta+=gpu-int(x['observed_pim_ticks'])-v[t,l]['attention_scores.feedback']
    details.append(dict(peers=n,steps=len(tok),first_forced_probe=first,
       equal_B2_B3_through=first-1 if first else len(tok),replaced_calls=changed,probes=probes,
       frozen_residual_B2_minus_B3_us=delta/US,independent_B2_timing=0,note='holds other costs fixed after divergence; no contention or queue recomputation'))
mismatches=[]
def numerics(p,q,n):
    with np.load(src(p/'numerical.npz'),allow_pickle=False) as a, np.load(src(q/'numerical.npz'),allow_pickle=False) as b:
        assert np.array_equal(a['prompt'],b['prompt'])
        x=a['logits'];y=b['logits']
        with np.load(next((O/'gpu-longer').glob('2026*'))/'numerical.npz',allow_pickle=False) as g:
            assert np.array_equal(g['prompt'],a['prompt'])
            prompt=g['prompt'];ref=g['tokens'][:len(x)]
        pinned=np.vstack([prompt[:,-1],ref[:-1]])
        assert np.array_equal(a['decode_inputs'].reshape(ref.shape),pinned) and np.array_equal(b['decode_inputs'].reshape(ref.shape),pinned)
        for t,l in np.argwhere(a['tokens']!=b['tokens']):
            i=int(a['tokens'][t,l]);j=int(b['tokens'][t,l])
            mismatches.append(dict(peers=n,step=int(t)+1,batch_slot=int(l)+1,fixed_top1=i,online_top1=j,
             gpu_reference_top1=int(ref[t,l]),fixed_i=float(x[t,l,i]),fixed_j=float(x[t,l,j]),online_i=float(y[t,l,i]),online_j=float(y[t,l,j]),
             tied_in_fixed=int(x[t,l,i]==x[t,l,j]),fixed_top1_count=int(np.sum(x[t,l]==x[t,l,i])),online_top1_count=int(np.sum(y[t,l]==y[t,l,j]))))
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        assert np.array_equal(a['tokens'],x.argmax(axis=-1).reshape(a['tokens'].shape))
        assert np.array_equal(b['tokens'],y.argmax(axis=-1).reshape(b['tokens'].shape))
        dif=np.abs(x.astype(np.float32)-y.astype(np.float32))
        return dict(peers=n,left=p.name,right=q.name,paired_positions=int(a['tokens'].size),identical_pinned_inputs=int(pinned.size),fixed_matches_gpu=int((a['tokens']==ref).sum()),online_matches_gpu=int((b['tokens']==ref).sum()),
            output_positions_differing_logits=int((dif.max(axis=-1)>0).sum()),mean_abs_logit_delta=float(dif.mean()),
            logits_overall_relative_L2=float(np.linalg.norm(dif.ravel())/np.linalg.norm(x.astype(np.float32).ravel())),
            token_matches=int((a['tokens']==b['tokens']).sum()),all_logits_equal=int(np.array_equal(x,y)),logit_max_abs=float(abs(x-y).max()))
def main():
    logs=[];modes=[];details=[];matches=[];diff=[];pending=[]
    for n,(p,q) in PAIRS.items():
        if not all((z/'execution.json').exists() for z in (p,q)):
            pending.append(n);continue
        fixed=audit_native(p,n,'B0',logs);percall=audit_native(q,n,'B3',logs)
        replay(n,fixed,modes);isolate(n,percall,details)
        matches.append(numerics(p,q,n))
        if n==16:
            if (ALG/'execution.json').exists():
                audit_native(ALG,n,'B1',logs)
                matches.append(numerics(p,ALG,n))
            else:pending.append('B1')
    for (n,end),rows in groups(logs,'peers','steps').items():
        base=rows[0]
        assert base['arm']=='B0'
        for y in rows[1:]:
            diff.append(dict(peers=n,steps=end,arm=y['arm'],fixed_ms=base['decode_ms'],online_ms=y['decode_ms'],
                decode_saving_pct=pct(base['decode_ms'],y['decode_ms']),request_saving_pct=pct(base['request_ms'],y['request_ms']),
                first_AS_GPU_step=y['first_AS_GPU_step'],AS_GPU_calls=y['AS_GPU_calls'],forced_probes=y['forced_probes']))
    for name,vals in [('native',logs),('paired',diff),('dispatch-replay',modes),('probe-isolation',details),('numerics',matches)]:write('B-'+name+'.csv',vals)
    dump('B-top1-differences.json',mismatches)
    print('pending',pending,'comparisons',len(diff),'paired numerical checks',matches)
    dump('B-qa.json',dict(pending=pending,unique_native_runs=len(matches)+len(PAIRS)-sum(isinstance(x,int) for x in pending),
      pairs=len(diff),B2_independent_runs=0,control='same finite 8 GiB when loaded, sharded into 4, 8 or 16; matched token histories'))
    for s in ('active_study','r2c2_feedback','feedback_rule_study','feedback_link_study'):src(T/'src/paise'/(s+'.py'))
    receipt('B')
if __name__=='__main__':main()
