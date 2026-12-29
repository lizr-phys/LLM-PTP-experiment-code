"""Two natural-initialization checks plus prequential prediction errors under contention."""
from convergence import *
def empirical():
    data=[]
    s=table(V/'derived/stability-theory-comparison.csv')
    old_config=src(T/'configs/hardware/gpu_trace_512.json')
    main_config=src(T/'configs/hardware/gpu_trace_iccd_1000.json')
    o,n=(read(z) for z in (old_config,main_config))
    assert o['pim']==n['pim']
    assert o['gpu']['memory_bandwidth_GBs']==512 and n['gpu']['memory_bandwidth_GBs']==1000
    for (b,c,op),group in groups(s,'batch','context','operator').items():
        p=V/'cases'/f'b{b}-c{c}'
        base=read(p/'result.json')
        q=Path(group[0]['reference_path'])
        assert sha(src(q))==base['reference_sha256']
        assert base['hardware_sha256']==sha(old_config)
        mu=read(q)['means_ticks'][op]
        obs=[int(x['actual_ticks']) for x in table(p/'observations.csv') if x['operator']==op]
        assert len(obs)==80
        seq=obs[8:]
        for name,count in [('first_call',1),('eight_calls',8)]:
            prior=statistics.mean(obs[:count])
            bias=prior/mu-1
            for eps in (.01,.05,.10):
                theory,observed,outside=replay(seq,mu,bias,.8,eps)
                data.append(dict(B=b,C=c,op=op,estimator=name,warmup_excluded=8,validation_calls=len(seq),
                    tolerance=eps,initial_us=prior/US,reference_us=mu/US,signed_bias_pct=bias*100,
                    validation_static_mape_pct=100*statistics.mean(abs(prior/y-1) for y in seq),
                    theory_calls=theory,confirmation_calls=observed,confirmation_update=observed-7 if observed else None,
                    post_confirmation_violations=outside,censored=int(observed is None)))
    write('iteration-empirical-start.csv',data)
    summary=[]
    for (est,eps),vals in groups(data,'estimator','tolerance').items():
        checks=[v['confirmation_calls'] for v in vals if not v['censored']]
        bias=[abs(v['signed_bias_pct']) for v in vals]
        summary.append(dict(estimator=est,tolerance=eps,cases=len(vals),median_abs_bias_pct=statistics.median(bias),max_abs_bias_pct=max(bias),
            median_static_mape_pct=statistics.median(v['validation_static_mape_pct'] for v in vals),confirmed=len(checks),
            min_calls=min(checks,default=None),median_calls=statistics.median(checks) if checks else None,max_calls=max(checks,default=None),
            exact=sum(v['theory_calls']==v['confirmation_calls'] for v in vals),
            max_abs_gap=max((abs(v['theory_calls']-v['confirmation_calls']) for v in vals if not v['censored']),default=None),
            later_outside=sum(v['post_confirmation_violations']>0 for v in vals)))
    write('iteration-empirical-summary.csv',summary)
def prequential():
    done=[];series=[];summary=[]
    for n,p in [(0,F/'v2/fixed-idle'),(4,F/'v2/fixed-loaded'),(8,U/'results/B0-8-16'),(16,F/'stress16/fixed-loaded')]:
        if not (p/'execution.json').exists():continue
        complete(p);done.append(n)
        m=read(p/'manifest.json')
        assert m['return_workload']['peer_count']==n and m['feedback']['rule']=='static'
        v=events(p)
        a=m['native_profile']['attention_scores']
        predicted=a['pim_ticks']+a['runtime_ticks']
        assert predicted==9950696
        for l in range(12):
            eta=1.;past=[]
            for t in range(16):
                y=pathcost(v[t,l],'AS')
                series.append(dict(peers=n,layer=l,step=t+1,predicted_ticks=predicted,observed_ticks=y,
                   eta_before=eta,static_err_pct=100*(predicted/y-1),ema_err_pct=100*(eta*predicted/y-1)))
                past.append(y)
                if len(past)>=8:eta=.8*eta+.2*statistics.mean(past[-8:])/predicted
    write('iteration-load-errors.csv',series)
    for (n,),rows in groups(series,'peers').items():
        warm=[z for z in rows if z['step']>8]
        assert len(warm)==96
        summary.append(dict(peers=n,calls=len(rows),static_mape_pct=statistics.mean(abs(z['static_err_pct']) for z in rows),
            warm_calls=len(warm),warm_static_mape_pct=statistics.mean(abs(z['static_err_pct']) for z in warm),
            warm_ema_mape_pct=statistics.mean(abs(z['ema_err_pct']) for z in warm),
            warm_static_p95_pct=quantile([abs(z['static_err_pct']) for z in warm],.95),
            warm_ema_p95_pct=quantile([abs(z['ema_err_pct']) for z in warm],.95),
            layer_sequences_8_hits_1pct=sum(all(abs(z['ema_err_pct'])<=1 for z in group) for group in groups(warm,'layer').values()),
            layer_sequences_8_hits_5pct=sum(all(abs(z['ema_err_pct'])<=5 for z in group) for group in groups(warm,'layer').values())))
    write('iteration-load-summary.csv',summary)
    print('completed controls',done)
if __name__=='__main__':
    empirical();prequential();receipt('natural')
