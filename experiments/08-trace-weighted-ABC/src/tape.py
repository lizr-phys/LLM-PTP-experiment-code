"""Compile independent PIM operator samples and the recorded GPU cost model into timing inputs."""
from collect import *
from share import read,save
from traffic import service,MS,US,HZ
from admission import gpu_common
from paise.active_output import AttentionOutput
from dataclasses import replace
import statistics,math
def split(hw,s,b,canonical):
    h0,i,v=s.hidden,s.intermediate,s.vocab;ll=s.architecture=='llama'
    def elem(name,w,n=b,**kw):return hw.elementwise(name,n*w,n,w,**kw).upper_ticks
    norm=elem('rms_norm' if ll else 'norm_attention',h0,read_bytes=h0*(2 if ll else 4)+b*h0*2)
    first=elem('embedding',h0)
    pre=norm+hw.linear(3*h0,h0,b,with_bias=not ll).upper_ticks+canonical+(elem('rope',2*h0) if ll else 0)
    post=2*elem('residual_attention',h0)+norm+elem('silu_gate' if ll else 'gelu',i)
    post+=sum(hw.linear(a,x,b,with_bias=not ll).upper_ticks for a,x in [(h0,h0),(i,h0),(h0,i)])
    if ll:post+=hw.linear(i,h0,b).upper_ticks
    last=norm+hw.linear(v,h0,b).upper_ticks+elem('argmax',v)
    def soft(c):
        return elem('attention_scale',c,b*s.heads)+elem('softmax',c,b*s.heads)
    return first,pre,soft,post,last
def build(spec,registry):
    m,b,c,k=spec
    machine=h.hw;s=h.r.SPECS[m]
    packs={};inputs=[]
    for op in ('AS','AV'):
        f=packfile(spec,op)
        if not f.exists():raise FileNotFoundError(f)
        x=js(f);registry[str(f.relative_to(T))]=sha(f)
        assert x['ticks']>0 and x['detail']['simulated_ticks']==x['ticks']
        assert x.get('source',b*s.hidden*(c-1)*2)==b*s.hidden*(c-1)*2
        packs[op]=x['ticks']
    dd={}
    for seed in (62024,88731):
        p=find(spec,seed)
        for f in [p/'native.csv',p/'summary.json']:registry[str(f.relative_to(T))]=sha(f)
        meta=js(p/'summary.json')
        assert meta['tick_hz']==HZ and meta['seed']==seed and meta['numerical_checks']==4
        item=h.r.read_profiles(p.parent)[m,b,c][k]
        inputs.append(item['input_sha256'])
        for op in ('AS','AV'):
            setup=meta['initialization'][op]
            item[op]=replace(item[op],setup=setup['transfer']+packs[op]+setup['atu_setup']*(2 if op=='AS' else 1))
        dd[seed]=item
    assert inputs[0]!=inputs[1]
    prior,test=dd[62024],dd[88731]
    from types import SimpleNamespace
    def pack(layout,source_bytes=None):
        assert source_bytes==b*s.hidden*(c-1)*2
        return SimpleNamespace(upper_ticks=packs['AV' if hasattr(layout,'column_blocks') else 'AS'])
    machine.pack_cost=pack
    work=h.r.build_workload(h.planner,machine,(m,b,c),32,{k:test})
    alloc,scores=h.r.original_plan(machine,work,{k:prior})
    assert alloc.used_rows()<=machine.pim['data_rows']
    counts=tuple(map(int,alloc.counts))
    assert all(n in (0,s.layers) for n in counts) and counts[1]==0,counts
    assert counts[0]==s.layers*int(scores[0]>0)
    # Both arms share the same ATU frontend, installed K and initial scheduling information.
    if m==G:pref=sum(x[-1] for x in h.bound.prompt_operators(machine,s,b,c-1,c-1,True,True))
    else:pref=h.bound.common_prompt(m,b,c,'recorded_graph')['total_ticks']
    install=sum(test[x].setup*y for x,y in zip(('AS','AV'),counts))
    sel=machine.cost(32,8,8,1,descriptor=False).upper_ticks
    obs=machine.cost(80,24,20,1,descriptor=False).upper_ticks
    first,pre,soft,post,last=split(machine,s,b,test['canonical_kv_ticks'])
    es=[]
    if counts[0]:
        layout=layout_for('AS',s,machine,b,k)
        a0=AttentionOutput.from_layout(layout,c)
        ret0=service(a0.bytes)
        red0=a0.cost(machine).upper_ticks
        measured=[int(x['fused_reduce']) for x in read(find(spec,88731)/'native.csv') if x['operator']=='AS']
        assert set(measured)=={red0},(spec,measured,red0)
        before_return=test['AS'].pim-ret0-red0
        assert before_return>0
    else:before_return=0
    pg=h.planner.prefix
    maxr=k-c+1
    for j in range(maxr):
        z=c+j
        sf=soft(z)
        gpu=pg.gpu_scores(machine,s,b,z).upper_ticks
        val=pg.gpu_values(machine,s,b,z).upper_ticks
        if counts[0]:
            o=AttentionOutput.from_layout(layout,z);ret=service(o.bytes);red=o.cost(machine).upper_ticks
            assert o.bytes==b*s.heads//4*z*32
        else:ret=red=0
        if j in (0,1,15,31,maxr-1):
            assert first+last+(pre+sf+post)*s.layers==gpu_common(machine,s,b,z,test['canonical_kv_ticks'])
        es.append([gpu,val,sf,ret,red])
    base=h.r.manuscript_ticks(machine,work,{k:test},alloc,scores,'paise')-install
    online=h.r.manuscript_ticks(machine,work,{k:test},alloc,scores,'manuscript-ema')-install
    forecast=prior['AS'].pim+prior['AS'].mirror
    out=dict(model=m,b=b,c=c,cap=k,model_cap=s.max_sequence,layers=s.layers,k_bytes_per_token=2*s.layers*s.hidden,
        prompt=pref,setup=install,as_layers=counts[0],av_layers=counts[1],score=scores[0],forecast=forecast,
        threshold=(1+scores[0]/forecast if counts[0] else None),prior_gpu=prior['AS'].gpu,holdout=test['AS'].pim+test['AS'].mirror,
        mirror=test['AS'].mirror if counts[0] else 0,select=sel,sample=obs,first=first,pre=pre,post=post,last=last,
        before_return=before_return,base32=base,online32=online)
    ref=[v for v in read(J/'analysis/horizontal-replay.csv') if v['model']==m and int(v['B'])==b and int(v['C'])==c and int(v['K'])==k and v['system']=='AB-fixed-K' and v['R']=='32']
    assert len(ref)==int(spec in h.GRIDS)
    if ref:
        for x,y in [('prefill_ms',pref),('init_ms',install),('decode_ms',online)]:assert abs(float(ref[0][x])*MS-y)<.01,(spec,x,y,ref[0][x])
    out['matched05']=int(bool(ref))
    return out,es
def main():
    info=[];reg={};out={}
    for f in [Path(h.r.__file__),Path(h.bound.__file__),Path(h.planner.__file__),h.r.HARDWARE,
              J/'src/horizontal.py',J/'analysis/horizontal-replay.csv',Path(h.PROF),Path(h.LIB),
              *[T/f'src/paise/{m}.py' for m in ('feedback_rule_study','r2c2_feedback','scheduler','hardware','active_output','layout','dla_trace')],
              h.SC/'prefix-model.py',h.SC/'admission.py',h.G/'guarded_cost.py',T/h.hw.pim['system_ini'],T/h.hw.pim['device_ini']]:
        reg[str(f.relative_to(T))]=sha(f)
    for spec in GRID:
        print('compile',*spec,flush=True)
        row,es=build(spec,reg);info.append(row);out['-'.join(map(str,spec))]=dict(**row,terms=es)
        print('AS',row['as_layers'],'eta',row['threshold'],'prior',row['forecast'],'holdout',row['holdout'],flush=True)
    save('timing-shapes.csv',info)
    dump(Z/'checks/timing-sources.json',reg)
    (R/'timing.json').write_text(json.dumps(out,allow_nan=False,separators=(',',':'))+'\n')
    print('verified',len(out),'shapes across',sum(v['matched05'] for v in info),'shared 05 anchors')
if __name__=='__main__':main()
