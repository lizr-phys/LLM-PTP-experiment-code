"""Fixed-history prediction audit and EMA replays. No trace is counted twice as a replicate."""
from shared import *
W=HIT=8
def replay(seq,mu,bias,lam,eps):
    p0=mu*(1+bias);n=0;estimate=p0;confirm=None;tail=[]
    for k in range(W,len(seq)+1):
        estimate=lam*estimate+(1-lam)*sum(seq[k-W:k])/W
        err=abs(estimate/mu-1)
        n=n+1 if err<=eps+1.e-13 else 0
        if confirm is None and n>=HIT:confirm=k
        if confirm is not None:tail.append(err)
    first=next(k for k in range(1,2000) if abs(bias)*lam**k<=eps+1.e-13)
    theoretical=first+W+HIT-2
    return theoretical,confirm,sum(x>eps+1.e-13 for x in tail)
def main():
    origin=table(V/'derived/stability-theory-comparison.csv')
    assert len(origin)==504
    bycase=groups(origin,'batch','context','operator')
    assert len(bycase)==24
    old=[];scan=[];natural=[]
    for (b,c,op),refrows in sorted(bycase.items()):
        case=V/'cases'/f'b{b}-c{c}'
        v=read(case/'result.json')
        a=src(Path(refrows[0]['reference_path']))
        assert v['status']=='passed' and v['reference_sha256']==sha(a)
        reference=read(a)
        assert reference['status']=='passed' and reference['mode']=='calibration'
        assert v['tick_hz']==reference['tick_hz']==HZ
        assert v['hardware_sha256']==reference['hardware_sha256']
        mu=reference['means_ticks'][op]
        samples=[x for x in table(case/'observations.csv') if x['operator']==op]
        seq=[int(x['actual_ticks']) for x in samples]
        elapsed=[int(x['total_ticks']) for x in table(case/'steps.csv')]
        assert len(seq)==80==len(elapsed)
        assert all(x['resource']=='pim' and math.isclose(float(x['predicted_ticks']),.01*mu) for x in samples)
        assert sum(elapsed)==v['formal_ticks']
        label=dict(batch=b,context=c,operator=op,seed=v['seed'])
        natural.append(dict(**label,scope='calibration_reuse_not_PAISE',reference_calls=reference['samples'],
            same_input_hash=int(v['input_sha256']==reference['input_sha256']),calibration_us=mu/US,observed_us=statistics.mean(seq)/US,
            mean_gap_pct=100*(mu/statistics.mean(seq)-1),mape_pct=statistics.mean(abs(mu/x-1) for x in seq)*100))
        for x in refrows:
            theo,obs,later=replay(seq,mu,-.99,float(x['lambda_value']),.01)
            assert obs==int(x['actual_confirmed_observation']) and theo==int(x['ideal_confirmed_observation'])
            assert later==int(x['later_out_of_bound_count'])
            old.append(obs-theo)
        for bias in (-.99,-.8,-.5,-.2,0,.2,.5,.8):
            for lam in (.7,.8,.9):
                for eps in (.01,.05,.10):
                    th,ob,later=replay(seq,mu,bias,lam,eps)
                    scan.append(dict(**label,bias=bias,smoothing=lam,tolerance=eps,theory_calls=th,
                                     confirmation_calls=ob,updates=None if ob is None else ob-W+1,
                                     censored=int(ob is None),later_outside=later,
                                     delta=None if ob is None else ob-th,
                                     single_layer_elapsed_ms=None if ob is None else sum(elapsed[:ob])/MS))
    write('iteration-sensitivity.csv',scan);write('iteration-calibration.csv',natural)
    result=[]
    for labels,q in groups(scan,'bias','smoothing','tolerance').items():
        vals=[x['confirmation_calls'] for x in q if not x['censored']]
        result.append(dict(bias=labels[0],smoothing=labels[1],tolerance=labels[2],n=len(q),confirmed=len(vals),theory_calls=q[0]['theory_calls'],
                min_calls=min(vals,default=None),median_calls=statistics.median(vals) if vals else None,max_calls=max(vals,default=None),
                exact=sum(x['delta']==0 for x in q),later_escape=sum(x['later_outside']>0 for x in q)))
    write('iteration-groups.csv',result)
    actual=[];sums=[]
    mirror=read(C/'paise/manifest.json')['native_profile']
    for case,base,op in [('PAISE',C/'paise','AS'),('AttAcc_placement',H/'attacc-placement-fast','AS'),
            ('AttAcc_placement',H/'attacc-placement-fast','AV'),('LLM-PTP',C/'llm-ptp','AS')]:
        # AV resident timings are observed only on the forced placement. Do not impute PAISE AV.
        meta=read(base/'manifest.json');complete(base)
        profile=(mirror if case!='LLM-PTP' else meta['native_profile'])['attention_scores' if op=='AS' else 'attention_values']
        pred=profile['pim_ticks']+profile['runtime_ticks']
        events_by_call=events(base)
        ev=table(base/'feedback.csv') if case=='LLM-PTP' else []
        errors=[]
        for layer in range(12):
            eta=1.;window=[]
            for t in range(16):
                v=events_by_call[t,layer]
                a=pathcost(v,op)
                if ev:
                    r=ev[12*t+layer]
                    assert int(r['layer'])==layer and int(r['token'])==t
                    assert pred==int(r['predicted_pim_ticks'])
                    assert a==int(r['observed_pim_ticks']),(t,layer,a,r['observed_pim_ticks'],v)
                    assert math.isclose(float(r['eta_before']),eta)
                assert a>0
                err=100*(pred/a-1);errors.append(err)
                actual.append(dict(system=case,operator=op,layer=layer,step=t+1,context=768+t,static_ticks=pred,
                                 observed_ticks=a,signed_error_pct=err,abs_error_pct=abs(err),
                                 ema_prior_error_pct=100*(eta*pred/a-1),prior_eta=eta))
                window.append(a)
                if len(window)>=W:eta=.8*eta+.2*statistics.mean(window[-W:])/pred
        ab=list(map(abs,errors))
        warm=[x for x in actual if x['system']==case and x['operator']==op and x['step']>8]
        sums.append(dict(system=case,operator=op,prediction='same profile' if case!='AttAcc_placement' else 'transferred DLA probe',
            n=len(ab),mean_signed_pct=statistics.mean(errors),median_abs_pct=statistics.median(ab),mean_abs_pct=statistics.mean(ab),
            p95_abs_pct=quantile(ab,.95),max_abs_pct=max(ab),le1=sum(x<=1 for x in ab),le5=sum(x<=5 for x in ab),le10=sum(x<=10 for x in ab),
            warm_static_mape_pct=statistics.mean(x['abs_error_pct'] for x in warm),
            warm_ema_mape_pct=statistics.mean(abs(x['ema_prior_error_pct']) for x in warm)))
    write('iteration-natural.csv',actual);write('iteration-natural-summary.csv',sums)
    report=dict(historical=len(old),historical_exact=old.count(0),historical_max_diff=max(map(abs,old)),grid=len(scan),
          exact=sum(x['delta']==0 for x in scan),censored=sum(x['censored'] for x in scan),
          later_escape=sum(x['later_outside']>0 for x in scan),max_abs_gap=max(abs(x['delta']) for x in scan if x['delta'] is not None),
          same_input_hash=sum(x['same_input_hash'] for x in natural),natural_n=len(actual),independent_prompt_batches=1)
    print(report)
    dump('iteration-qa.json',report);receipt('iteration')
if __name__=='__main__':main()
