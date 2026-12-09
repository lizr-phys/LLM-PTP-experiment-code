#!/usr/bin/env python3
"""Read-only reconciliation of the historical heat map and epsilon pilot."""
import argparse,csv,hashlib,json,math,re,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from paise.r2c2_feedback import EMAFeedback

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def write_csv(p,data):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def stat(p,key):
    a=re.findall(r'^'+key+r'\s+(\d+)\s',p.read_text(),re.M)
    if len(a)!=1:raise ValueError('Expected one final stat '+str(p))
    return int(a[0])
def check(cell,new,manifest):
    result=read(cell/'result.json');execution=read(cell/'execution.json')
    if execution['exit_code']!=0:raise ValueError('Failed execution '+str(cell))
    expected=execution.get('output_sha256',{}) if new else {}
    for n in ('result.json','observations.csv','steps.csv','events.jsonl','theory-before-sampling.json'):
        p=cell/n;h=sha(p)
        wanted=expected.get(n) if new else execution.get(n.replace('.','_')+'_sha256')
        if wanted is None and n=='result.json':wanted=execution.get('result_sha256')
        if wanted!=h:raise ValueError('Raw evidence hash '+str(p))
        manifest.append(dict(path=str(p),sha256=h,bytes=p.stat().st_size))
    rr=rows(cell/'observations.csv');ss=rows(cell/'steps.csv')
    observed=defaultdict(list)
    for r in rr:
        key=(r['phase'],int(r['stage_step'])) if new else int(r['step'])
        observed[key].append(r)
    for s in ss:
        key=(s['phase'],int(s['stage_step'])) if new else int(s['step'])
        if len(observed[key])!=2:raise ValueError('AS/AV coverage')
        summed=sum(int(x['actual_ticks']) for x in observed[key])+int(s['maintenance_ticks'])+int(s['softmax_scale_ticks'])
        if summed!=int(s['total_ticks']):raise ValueError('Step time mismatch')
    formal=sum(int(s['total_ticks']) for s in ss)
    if formal!=(result['calibration_ticks']+result['evaluation_ticks'] if new else result['formal_ticks']):
        raise ValueError('Stage sum mismatch')
    event_sum=0;previous=None
    with (cell/'events.jsonl').open() as f:
        for line in f:
            e=json.loads(line)
            if previous is not None and previous!=e['start_tick']:raise ValueError('Event discontinuity')
            if e['end_tick']-e['start_tick']!=e['duration_ticks']:raise ValueError('Event duration')
            previous=e['end_tick'];event_sum+=e['duration_ticks']
    if event_sum!=formal:raise ValueError('Exclusive events mismatch')
    final=stat(cell/'m5out/stats.txt','finalTick')
    if stat(cell/'m5out/stats.txt','simFreq')!=result['tick_hz']:raise ValueError('Tick units')
    if new:
        summed=sum(result[k] for k in ('startup_other_ticks','initialization_ticks','warmup_ticks','calibration_ticks','evaluation_ticks'))
        if final!=result['total_ticks'] or final!=summed:raise ValueError('Full time mismatch')
        if result['status']=='calibration_budget_exhausted' and (result['evaluation_ticks']!=0 or any(s['phase']=='evaluation' for s in ss)):
            raise ValueError('Censored work included')
    return result,rr,ss,final

def replay(rr,epsilon,smoothing,bias):
    # Candidate: freeze each operator after H=8 valid updates within true epsilon.
    # Privileged-reference diagnostic only; no deployable stopping claim.
    states={op:EMAFeedback(smoothing,8) for op in ('AS','AV')}
    frozen={op:False for op in states};streak=dict.fromkeys(states,0)
    confirmed=dict.fromkeys(states,None);calls=0
    divergence=None
    for row in rr:
        op=row['operator'];fb=states[op];step=int(row['step'])
        decision='pim' if fb.eta*float(row['predicted_ticks'])<float(row['gpu_cost_ticks']) else 'gpu'
        if decision!=row['resource']:
            divergence=dict(step=step,operator=op,recorded=row['resource'],candidate=decision)
            break # Never reuse an unobserved counterfactual PIM latency.
        if decision=='pim' and not frozen[op]:
            fb.observe(float(row['actual_ticks']),float(row['predicted_ticks']));calls+=1
            if fb.updates:
                error=abs(fb.eta*(1+bias)-1)
                streak[op]=streak[op]+1 if error<=epsilon+1e-12 else 0
                if streak[op]>=8:
                    frozen[op]=True;confirmed[op]=step
    return dict(epsilon=epsilon,same_recorded_device_path=divergence is None,first_divergence=divergence,
                confirmation_AS=confirmed['AS'],confirmation_AV=confirmed['AV'],observe_calls=calls,
                no_counterfactual_latency_used=True,reference_informed_diagnostic_only=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--epsilon',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results'):raise ValueError('New project results directory required')
    out.mkdir(parents=True)
    manifest=[];old=[];objects={};freezes=[]
    plan=read(a.old/'plan.json')
    for c in plan['cases']:
        if c['tag']!='scale':continue
        cell=a.old/'cases'/c['name'];r,rr,ss,final=check(cell,False,manifest)
        if (r['batch'],r['context'],r['capacity'],r['seed'],r['samples'],r['bias'])!=(c['batch'],c['context'],1024,7,32,-.99):
            raise ValueError('Historical geometry')
        for row in rr:
            decision='pim' if float(row['eta_before'])*float(row['predicted_ticks'])<float(row['gpu_cost_ticks']) else 'gpu'
            if decision!=row['resource']:raise ValueError('Recorded decision')
        objects[c['name']]=(r,rr,ss,final)
        old.append(dict(case=c['name'],batch=r['batch'],context=r['context'],mode=r['mode'],
            fragment_ticks=r['formal_ticks'],full_ticks=final,
            common_prefix_ticks=final-r['formal_ticks'],tick_hz=r['tick_hz']))
        if r['mode']=='online':
            baseline_calls=sum(x['resource']=='pim' for x in rr)
            for eps in (.01,.20):
                replayed=replay(rr,eps,r['lambda_value'],r['bias'])
                freezes.append(dict(case=c['name'],batch=r['batch'],context=r['context'],
                    recorded_observe_calls=baseline_calls,**replayed,
                    recorded_fragment_ms=r['formal_ticks']/r['tick_hz']*1000,
                    performance_status='no_new_simulation; identical paths only' if replayed['same_recorded_device_path'] else 'counterfactual_requires_new_simulation'))
    pairs=[]
    for q in rows(a.old/'derived/paired-performance.csv'):
        if q['tag']!='scale' or q['mode']!='online':continue
        f=objects[q['fixed_case']];o=objects[q['comparison_case']]
        ratio=f[0]['formal_ticks']/o[0]['formal_ticks']
        if abs(ratio-float(q['actual_speedup']))>1e-12:raise ValueError('Heat-map mismatch')
        if f[3]-f[0]['formal_ticks']!=o[3]-o[0]['formal_ticks']:raise ValueError('Common prefix differs')
        pairs.append(dict(batch=o[0]['batch'],context=o[0]['context'],initial_bias=o[0]['bias'],
            fixed_fragment_ms=f[0]['formal_ticks']/f[0]['tick_hz']*1000,
            online_fragment_ms=o[0]['formal_ticks']/o[0]['tick_hz']*1000,
            fixed_over_online_fragment=ratio,heatmap_label=f'{ratio:.2f}x',
            fixed_full_ms=f[3]/f[0]['tick_hz']*1000,online_full_ms=o[3]/o[0]['tick_hz']*1000,
            fixed_over_online_including_common_prefix=f[3]/o[3],
            baseline_is_original_author_PAISE=False,fixed_case=q['fixed_case'],online_case=q['comparison_case']))
    eps=[];newobjects={}
    for cell in sorted((a.epsilon/'cases').iterdir()):
        if not (cell/'result.json').is_file():continue
        r,rr,ss,final=check(cell,True,manifest);newobjects[cell.name]=(r,rr,ss,final)
        eval_rr=[x for x in rr if x['phase']=='evaluation']
        if r['policy']=='online' and (r['feedback_observe_calls']!=sum(x['resource']=='pim' for x in eval_rr)):
            raise ValueError('Normal work feedback double counting')
        eps.append(dict(case=cell.name,policy=r['policy'],status=r['status'],bias=r['bias'],
            calibration_observations=r['calibration_observations'],calibration_ticks=r['calibration_ticks'],
            evaluation_ticks=r['evaluation_ticks'],total_ticks=r['total_ticks'],feedback_observe_calls=r['feedback_observe_calls'],
            tick_hz=r['tick_hz']))
    key='b8-c512-s7-d20-'
    r1=newobjects[key+'two_stage_oracle-e100-r32'][0]
    r20=newobjects[key+'two_stage_oracle-e2000-r32'][0]
    static=newobjects['paise-paper-static-b8-c512-s7-r32'][0]
    ratio=r1['total_ticks']/r20['total_ticks']
    paper=newobjects['paise-paper-static-b8-c512-s7-r32']
    dec=read(a.epsilon/'cases'/'paise-paper-static-b8-c512-s7-r32'/'paper-decisions.json')
    if dec['actual_resources']!={'AS':'gpu','AV':'gpu'}:raise ValueError('Paper resource mismatch')
    for horizon,planned in dec['decisions_by_horizon'].items():
        if planned['allocation']['algorithm']!='paper.py::algorithm1':raise ValueError('Not Algorithm1')
    if len(pairs)!=12 or len(old)!=36 or len(eps)!=17:raise ValueError('Coverage')
    write_csv(out/'heatmap-recomputed.csv',pairs);write_csv(out/'old-cases-verified.csv',old)
    write_csv(out/'online-freeze-diagnostic.csv',freezes);write_csv(out/'epsilon-cases-verified.csv',eps)
    dump(out/'raw-evidence-manifest.json',manifest)
    summary=dict(status='passed',actual_new_gem5_runs=0,old_scale_cases_verified=len(old),heatmap_cells_recomputed=len(pairs),
        epsilon_cases_verified=len(eps),raw_files_SHA256_verified=len(manifest),
        old_metrics='fixed eta1 / continuous-online formal fragment time; -99% controlled bias; 32 normal tasks',
        new_metrics='matched PAISE model / extra-calibration-plus-32-followup total time; +20% bias',
        old_fixed_is_not_verified_original_PAISE_algorithm=True,
        old_epsilon_is_analysis_only=True,
        two_stage_epsilon20_vs_epsilon1_total=ratio,
        two_stage_epsilon20_vs_PAISE_total=static['total_ticks']/r20['total_ticks'],
        same_device_path_freeze_diagnostics=sum(x['same_recorded_device_path'] for x in freezes),
        freeze_diagnostics_total=len(freezes),
        freeze_diagnostic_reference_informed=True,freeze_diagnostic_not_new_performance_measurement=True,
        saved_feedback_calls_by_epsilon={str(e):sum(x['recorded_observe_calls']-x['observe_calls'] for x in freezes if x['epsilon']==e) for e in (.01,.20)},
        conclusion='Arithmetic and raw timings reconcile. Cross-study chaining is invalid: different policy, bias, metric, and baseline. No additional online algorithm speedup established.',
        scheduler_feedback_hardware_time_modeled=False,
        new_source_sha256=sha(Path(__file__)),git_head_source='450abaae8bee93e17c69a1f80cb74ca7a2aa0761')
    dump(out/'audit.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
