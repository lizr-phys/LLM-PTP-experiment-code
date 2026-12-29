"""Counterfactual standardized 896 probe. Overlay finite traffic on the new native idle trace."""
import itertools,math
from traffic import *
from share import read,save,Q
from collect import G,BUCKETS,BS,js,R
from paise.feedback_rule_study import feedback_score
from paise.r2c2_feedback import EMAFeedback
def template(arm):
    p=R/arm;r=js(p/'end.json')
    t=r['timing'];packets=[]
    for e in read(p/'operators.csv'):
        if e['phase']!='decode' or e['name']!='as.link_return':continue
        token,layer=int(e['token']),int(e['layer'])
        assert len(packets)==12*token+layer
        dur=int(e['duration_ticks']);assert dur==service(int(e['read_bytes']))
        packets.append((int(e['start_tick'])-t['start_tick'],dur))
    assert len(packets)==384==r['checked_PIM']
    hist=read(p/'feedback.csv') if arm[4]=='1' else []
    assert not hist or all(v['resource']=='pim' for v in hist)
    return t['start_tick'],t['simulated_ticks'],packets,hist
def overlay(lane,start,packets,hist):
    states=[EMAFeedback(.8,8) for _ in range(12)] if hist else None
    extra=0;peaks=0;peaketa=1.
    for i,(offset,duration) in enumerate(packets):
        if hist:
            row=hist[i];assert int(row['layer'])==i%12
            state=states[i%12]
            p=int(row['predicted_pim_ticks'])
            peaketa=max(peaketa,state.eta)
            if feedback_score('algorithm1_subtract',float(row['static_incentive_ticks']),p,7807898,state.eta)<=0:
                return None,peaks,i,peaketa
        wait,n=lane.send(start+offset+extra,duration)
        peaks=max(peaks,n);extra+=wait
        if hist:state.observe(int(row['observed_pim_ticks'])+wait,p)
    assert sum(lane.q)+lane.idle+lane.extra==lane.offered
    return extra,peaks,None,peaketa
def benchmark(arm,pre,dec,packets,hist):
    old=js(Q/'results'/arm/'end.json')
    start=2*MS
    lane=Link([(start,service(2**29))]*16)
    wait,n,index,eta=overlay(lane,0,packets,hist)
    actual=None
    if hist:
        actual=next(i for i,v in enumerate(read(Q/'results'/arm/'feedback.csv')) if v['resource']=='gpu')
        assert index is not None
    else:assert wait is not None
    native=old['timing']['simulated_ticks']
    return dict(arm=arm,pressure_streams=n,observed_native_ms=native/MS,replay_if_unchanged_ms=(dec+wait)/MS if wait is not None else '',
        static_relative_error_pct=100*(dec+wait-native)/native if wait is not None else '',
        native_first_GPU_step=actual//12+1 if actual is not None else '',replay_first_GPU_step=index//12+1 if index is not None else '',
        native_call_index0=actual if actual is not None else '',replay_call_index0=index if index is not None else '',
        signed_call_difference=index-actual if actual is not None else '')
def probes(tag,arm,pre,dec,packets,hist):
    events=exports(tag,18432,1);base=Link(events);data=[];peaketa=max([float(r['eta_before']) for r in hist]+[1.])
    n=0;conflicts=0;highest=0;total=0;eligible=0
    for i,b in enumerate(mix(tag,BUCKETS[G],BS[G],10)):
        t=b.release+pre
        base.advance(t)
        n+=b.n
        if base.q or (base.i<len(events) and events[base.i][0]<t+dec):
            eligible+=b.n
            lane=base.clone()
            extra,peak,changed,eta=overlay(lane,t,packets,hist)
            assert changed is None,('cannot reuse native measurements after divergent feedback',tag,arm,i,changed)
            peaketa=max(eta,peaketa);highest=max(peak,highest)
            if extra:
                data.append(dict(trace=tag,arm=arm,batch=i,weight=b.n,peak=peak,packets=lane.overlaps,extra_ticks=extra))
                total+=b.n*extra
                conflicts+=b.n
    base.check()
    return dict(trace=tag,arm=arm,weighted_n=n,opportunity=eligible,interference=conflicts,peak=highest,extra_ticks=total,
                peak_eta=peaketa if hist else None,idle_ticks=dec,setup_prefix=pre),data
def main():
    times=[];details=[];budget=[];validate=[]
    for bits in itertools.product('01',repeat=3):
        arm='ABC'+''.join(bits)
        pre,dec,packets,hist=template(arm)
        validate.append(benchmark(arm,pre,dec,packets,hist))
        chunks=[]
        for tag in SOURCES:
            summary,events=probes(tag,arm,pre,dec,packets,hist)
            chunks.append(summary);details.extend(events)
        chunks.append(dict(trace='pooled',arm=arm,**{k:sum(x[k] for x in chunks) for k in ('weighted_n','opportunity','interference','extra_ticks')},
                           peak=max(x['peak'] for x in chunks),peak_eta=max(x['peak_eta'] for x in chunks) if hist else None,idle_ticks=dec,setup_prefix=pre))
        for x in chunks:
            n=x['weighted_n'];extra=x['extra_ticks']/n
            x.update(interference_pct=100*x['interference']/n,mean_extra_us=extra/US)
            budget.append(x)
            times.append(dict(scenario='probe-896-'+x['trace'],arm=arm,decode_ms=(dec+extra)/MS,request_ms=(pre+dec+extra)/MS))
        print(arm,'overlap weighted',chunks[-1]['interference'],'max simultaneous',chunks[-1]['peak'],'wait us',chunks[-1]['mean_extra_us'],flush=True)
    save('probe-times.csv',times);save('probe-support.csv',budget);save('probe-validation.csv',validate)
    if details:save('probe-nonzero.csv',details)
    print('no divergent decisions on standardized probes')
if __name__=='__main__':main()
