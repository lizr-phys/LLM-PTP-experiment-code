#!/usr/bin/env python3
"""Reconstruct every matched comparison from verified raw actual executions."""
import argparse,csv,json,re,sys,math
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from run_r2c2_epsilon_pilot import sha,dump
from paise.r2c2_matched import OnlineController
from paise.r2c2_epsilon import StopState,ideal_confirmation
def read(p):return json.loads(p.read_text())
def csvrows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def verify(cell,case):
 e=read(cell/'execution.json');r=read(cell/'result.json')
 if e['exit_code']!=0:raise ValueError('nonzero execution '+case['name'])
 if any(r[k]!=case[k] for k in ('batch','context','capacity','seed','bias','epsilon','samples')):raise ValueError('case identity mismatch')
 if any(r[k]!=e[k] for k in ('input_sha256','reference_sha256')):raise ValueError('input provenance mismatch')
 for rel,h in e['output_sha256'].items():
  if sha(cell/rel)!=h:raise ValueError('changed evidence '+str(cell/rel))
 rr=csvrows(cell/'observations.csv');ss=csvrows(cell/'steps.csv');by=defaultdict(list)
 for x in rr:by[(x['phase'],int(x['stage_step']))].append(x)
 for s in ss:
  ops=by[(s['phase'],int(s['stage_step']))]
  if len(ops)!=2:raise ValueError('operator coverage')
  if sum(int(x['actual_ticks']) for x in ops)+int(s['maintenance_ticks'])+int(s['softmax_scale_ticks'])!=int(s['total_ticks']):raise ValueError('step sum')
 evals=[s for s in ss if s['phase']=='evaluation'];cals=[s for s in ss if s['phase']=='calibration']
 if len(evals)!=(case['samples'] if r['status']=='passed' else 0):raise ValueError('equal workload')
 if sum(int(x['total_ticks']) for x in evals)!=r['evaluation_ticks'] or sum(int(x['total_ticks']) for x in cals)!=r['calibration_ticks']:raise ValueError('phase sum')
 total=sum(r[k] for k in ['startup_other_ticks','initialization_ticks','warmup_ticks','calibration_ticks','evaluation_ticks'])
 if total!=r['total_ticks']:raise ValueError('total')
 stats=(cell/'m5out/stats.txt').read_text()
 if int(re.findall(r'^finalTick\s+(\d+)',stats,re.M)[-1])!=total:raise ValueError('gem5 final tick')
 end=None;event_sum=0
 with (cell/'events.jsonl').open() as f:
  for line in f:
   x=json.loads(line)
   if end is not None and end!=x['start_tick']:raise ValueError('event gap')
   if x['end_tick']-x['start_tick']!=x['duration_ticks']:raise ValueError('event duration')
   end=x['end_tick'];event_sum+=x['duration_ticks']
 if event_sum!=r['calibration_ticks']+r['evaluation_ticks']:raise ValueError('event sum')
 pims=sum(x['resource']=='pim' for x in rr);gpus=len(rr)-pims
 if r['checks']['pim_bitwise']!=16+pims or r['checks'].get('gpu_numerical',0)!=gpus:raise ValueError('numerical coverage')
 if case['policy'] in ['online','online_freeze','probe_freeze']:
  first={op:next(x for x in rr if x['operator']==op) for op in ['AS','AV']}
  controller=OnlineController({op:float(x['prediction_base']) for op,x in first.items()},
    {op:float(x['gpu_cost_ticks']) for op,x in first.items()},case['policy'],case['epsilon'])
  for s in evals:
   i=int(s['stage_step']);choice=controller.choose()
   for x in by[('evaluation',i)]:
    op=x['operator']
    if choice[op]!=x['resource']:raise ValueError('reconstructed placement')
    if abs(controller.states[op].feedback.eta-float(x['eta_before']))>1e-10:raise ValueError('eta before')
    controller.observe(op,x['resource'],int(x['actual_ticks']),i)
    if abs(controller.states[op].feedback.eta-float(x['eta_after']))>1e-10:raise ValueError('eta after')
  if controller.calls!=r['feedback_observe_calls']:raise ValueError('feedback calls')
 if case['policy']=='paper':
  pd=read(cell/'paper-decisions.json')
  if not pd['actual_plan_used'] or pd['plans'][str(case['samples'])]['allocation']['algorithm']!='paper.py::algorithm1':raise ValueError('paper Algorithm1')
  if any(x['resource']!=pd['actual_static_resources'][x['operator']] for x in rr):raise ValueError('static actual placement')
  rawplan=pd['plans'][str(case['samples'])]
  for x in rawplan['inputs']:
   if abs(x['predicted_service_ticks']+x['predicted_DLA_ticks']-x['full_prediction_ticks'])>1e-5:raise ValueError('split')
 if case['policy'].startswith('two_stage'):
  rule='observed' if case['policy']=='two_stage_observed' else 'oracle'
  states={op:StopState(rule,case['epsilon']) for op in ['AS','AV']}
  for s in cals:
   i=int(s['stage_step'])
   for x in by[('calibration',i)]:
    target=1/(1+case['bias']) if rule=='oracle' else None
    states[x['operator']].observe(int(x['actual_ticks']),float(x['prediction_base']),target)
   if all(q.ready() for q in states.values()) and i!=len(cals):raise ValueError('continued after stop')
  if (r['status']=='passed')!=all(x.ready() for x in states.values()):raise ValueError('stopping state')
 return r,rr,ss,e
def main():
 p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--partial',action='store_true');p.add_argument('--analysis-name',default='analysis');a=p.parse_args()
 out=a.study
 if '/' in a.analysis_name or '..' in a.analysis_name:raise ValueError('analysis directory name')
 dest=out/('preview' if a.partial else a.analysis_name)
 if dest.exists():raise ValueError('never overwrite analysis')
 dest.mkdir()
 plan=read(out/'plan.json')
 if (out/'resident-extension-plan.json').exists():
  plan['cases']=plan['cases']+read(out/'resident-extension-plan.json')['cases']
 if (out/'zero-control-plan.json').exists():
  plan['cases']=plan['cases']+read(out/'zero-control-plan.json')['cases']
 resident_plans={x['case']:x for x in read(out/'resident-baseline-plans-before-controls.json')['cases']}
 data={};summaries=[];manifest=[];theory=[];controllers=[]
 for c in plan['cases']:
  cell=out/'cases'/c['name']
  if not (cell/'execution.json').exists() or read(cell/'execution.json').get('exit_code') is None:
   if a.partial:continue
   raise ValueError('unfinished '+c['name'])
  r,rr,ss,e=verify(cell,c);data[c['name']]=(c,r,rr,ss,e)
  manifest.append(dict(case=c['name'],execution_sha256=sha(cell/'execution.json'),outputs=e['output_sha256']))
  if c['policy'].startswith('two_stage'):
   pred=ideal_confirmation(c['bias'],c['epsilon'])
   theory.append(dict(case=c['name'],policy=c['policy'],epsilon=c['epsilon'],predicted_noiseless_observations=pred['observations'],
    actual_observations=r['calibration_observations'],difference=r['calibration_observations']-pred['observations'],
    status=r['status'],oracle_theory_not_observed_rule_guarantee=True))
  for op,x in r.get('controller',{}).items():
   controllers.append(dict(case=c['name'],operator=op,**x))
  row=dict(case=c['name'],stage=c['stage'],policy=r['policy'],status=r['status'],batch=c['batch'],context=c['context'],capacity=1024,
    seed=c['seed'],bias=c['bias'],epsilon=c['epsilon'],normal_tasks=c['samples'],calibration_observations=r['calibration_observations'],
    feedback_calls=r['feedback_observe_calls'],tick_hz=r['tick_hz'],
    initialization_ms=r['initialization_ticks']/r['tick_hz']*1000,warmup_ms=r['warmup_ticks']/r['tick_hz']*1000,
    extra_calibration_ms=r['calibration_ticks']/r['tick_hz']*1000,evaluation_ms=r['evaluation_ticks']/r['tick_hz']*1000,
    total_ms=r['total_ticks']/r['tick_hz']*1000,formal_with_extra_ms=(r['calibration_ticks']+r['evaluation_ticks'])/r['tick_hz']*1000,
    PAISE_total_ms=None,PAISE_baseline_case=None,PAISE_baseline_policy=None,speedup_vs_PAISE_total=None,speedup_vs_PAISE_formal=None,speedup_vs_original_online_total=None,
    max_additional_ns_per_feedback_vs_PAISE=None,AS_PIM=r['resources']['AS'].get('pim',0),AV_PIM=r['resources']['AV'].get('pim',0),
    peak_RSS_MiB=e['peak_rss_bytes']/1024**2,wall_seconds=e['wall_seconds'])
  summaries.append(row)
 def key(x):return tuple(x[k] for k in ['batch','context','capacity','seed','bias','normal_tasks'])
 groups=defaultdict(dict)
 for row in summaries:groups[key(row)][row['policy']]=row
 for row in summaries:
  g=groups[key(row)];paper=g.get('paise_resident_static') or g.get('paise_paper_static');old=g.get('online')
  if paper and paper['policy']=='paise_paper_static':
   expected=resident_plans[paper['case']]['resident_allocation']['plan']['0']
   actual=read(out/'cases'/paper['case']/'paper-decisions.json')['actual_static_resources']
   actual={'attention_scores':actual['AS'],'attention_values':actual['AV']}
   if actual!=expected:raise ValueError('need actual resident baseline for '+paper['case'])
  if row['status']!='passed':continue
  if paper:
   candidate_run=data[row['case']][1];baseline_run=data[paper['case']][1]
   for identity in ['input_sha256','reference_sha256','hardware_sha256','tick_hz','startup_other_ticks','initialization_ticks','warmup_ticks']:
    if candidate_run[identity]!=baseline_run[identity]:raise ValueError('unmatched '+identity+' for '+row['case'])
   row['PAISE_total_ms']=paper['total_ms'];row['PAISE_baseline_case']=paper['case'];row['PAISE_baseline_policy']=paper['policy'];row['speedup_vs_PAISE_total']=paper['total_ms']/row['total_ms']
   row['speedup_vs_PAISE_formal']=paper['formal_with_extra_ms']/row['formal_with_extra_ms']
   if row['feedback_calls']:
    row['max_additional_ns_per_feedback_vs_PAISE']=(paper['total_ms']-row['total_ms'])*1e6/row['feedback_calls']
  if old:row['speedup_vs_original_online_total']=old['total_ms']/row['total_ms']
 write_csv(dest/'summary.csv',summaries);dump(dest/'evidence-manifest.json',manifest)
 coverage=[]
 for c,r,rr,ss,e in data.values():
  target=1/(1+c['bias'])
  for op,state in r.get('controller',{}).items():
   interval=state['interval'];inside=None if interval is None else interval[0]<=target<=interval[1]
   coverage.append(dict(case=c['name'],operator=op,confirmed=state['frozen'],reference_in_past_envelope=inside,
    final_relative_error=state['eta']/target-1,epsilon=c['epsilon'],uses_reference_for_control=False))
  if c['policy']=='two_stage_observed':
   for op,state in r['confirmation'].items():
    interval=state['interval'];inside=None if interval is None else interval[0]<=target<=interval[1]
    coverage.append(dict(case=c['name'],operator=op,confirmed=state['first_confirmation'] is not None,
     reference_in_past_envelope=inside,final_relative_error=state['relative_reference_error'],epsilon=c['epsilon'],uses_reference_for_control=False))
 if coverage:write_csv(dest/'past-envelope-validation.csv',coverage)
 if theory:write_csv(dest/'theory-comparison.csv',theory)
 if controllers:write_csv(dest/'controller-states.csv',controllers)
 # Every short-R endpoint is an actually executed prefix, with extra work charged in full.
 prefixes=[]
 for c,r,rr,ss,e in data.values():
  if r['status']!='passed':continue
  steps=[x for x in ss if x['phase']=='evaluation']
  for n in [32,64,128]:
   if n>c['samples']:continue
   pdpath=out/'cases'/c['name']/'paper-decisions.json'
   if c['policy']=='paper':
    pd=read(pdpath)
    if pd['plans'][str(n)]['allocation']['plan']!=pd['plans'][str(c['samples'])]['allocation']['plan']:continue
   t=sum(int(x['total_ticks']) for x in steps[:n])
   prefix=r['startup_other_ticks']+r['initialization_ticks']+r['warmup_ticks']
   prefixes.append(dict(case=c['name'],policy=r['policy'],batch=c['batch'],context=c['context'],seed=c['seed'],bias=c['bias'],epsilon=c['epsilon'],
    normal_tasks=n,source_max_tasks=c['samples'],extra_calibration_ms=r['calibration_ticks']/r['tick_hz']*1000,
    evaluation_ms=t/r['tick_hz']*1000,total_ms=(prefix+r['calibration_ticks']+t)/r['tick_hz']*1000,
    independent_repeat=False,actual_physical_prefix=True))
 prefix_groups=defaultdict(dict)
 for x in prefixes:
  k=tuple(x[z] for z in ['batch','context','seed','bias','normal_tasks'])
  prefix_groups[k][x['policy']]=x
 for x in prefixes:
  g=prefix_groups[tuple(x[z] for z in ['batch','context','seed','bias','normal_tasks'])]
  b=g.get('paise_resident_static') or g.get('paise_paper_static')
  x['PAISE_total_ms']=b['total_ms'] if b else None
  x['speedup_vs_PAISE_total']=b['total_ms']/x['total_ms'] if b else None
 write_csv(dest/'executed-prefixes.csv',prefixes)
 # Use actual matched timelines to separate probing work from added tasks.
 mechanism=[]
 for x in summaries:
  if x['status']!='passed' or not x['PAISE_baseline_case']:continue
  c,r,_,ss,_=data[x['case']];_,b,_,bs,_=data[x['PAISE_baseline_case']]
  if x['policy']=='probe_freeze':
   k=max(z['initial_GPU_probe_count'] for z in r['controller'].values())
  else:k=0
  candidate=[int(z['total_ticks']) for z in ss if z['phase']=='evaluation']
  baseline=[int(z['total_ticks']) for z in bs if z['phase']=='evaluation']
  prefix_delta=sum(candidate[:k])-sum(baseline[:k])
  remaining_delta=sum(candidate[k:])-sum(baseline[k:])
  extra=r['calibration_ticks']
  delta=prefix_delta+remaining_delta+extra
  if delta!=r['total_ticks']-b['total_ticks']:raise ValueError('mechanism time decomposition')
  ms=1000/r['tick_hz']
  mechanism.append(dict(case=x['case'],policy=x['policy'],baseline_case=x['PAISE_baseline_case'],
   actual_useful_probe_window_tasks=k,extra_calibration_ms=extra*ms,
   normal_probe_window_relative_ms=prefix_delta*ms,remaining_normal_work_relative_ms=remaining_delta*ms,
   total_candidate_minus_PAISE_ms=delta*ms,
   probe_relative_time_is_comparison_of_executed_prefixes=True))
 if mechanism:write_csv(dest/'mechanism-comparison.csv',mechanism)
 forecast_path=out/'theory-prior-predictions.json'
 if forecast_path.exists() and theory:
  fore=next(x for x in read(forecast_path)['items'] if x['geometry']=='b8-c1024-p1024')
  forecast={x['epsilon']:x for x in fore['conditional_extra_calibration_forecasts']}
  compared=[]
  for x in prefixes:
   if x['batch']!=8 or x['context']!=1024 or x['bias']!=.8 or x['policy']!='two_stage_oracle' or x['PAISE_total_ms'] is None:continue
   pred=forecast[x['epsilon']];n=x['normal_tasks'];measured=x['PAISE_total_ms']-x['total_ms']
   expected=pred['predicted_net_saving_ticks_R'+str(n)]/1.2e9
   compared.append(dict(case=x['case'],epsilon=x['epsilon'],normal_tasks=n,
    predicted_break_even_R=pred['model_break_even_R'],predicted_net_saving_ms=expected,actual_net_saving_ms=measured,
    sign_agrees=(expected>0)==(measured>0),actual_endpoint_is_verified_physical_prefix=True))
  if compared:write_csv(dest/'prior-prediction-check.csv',compared)
 report=dict(status='partial' if a.partial else 'passed',registered_cases=len(plan['cases']),verified_actual_runs=len(data),
    complete_normal_workloads=sum(x['status']=='passed' for x in summaries),numerical_PIM_checks=sum(x[1]['checks']['pim_bitwise'] for x in data.values()),
    numerical_GPU_checks=sum(x[1]['checks'].get('gpu_numerical',0) for x in data.values()),transform_checks=sum(x[1]['checks']['transform_equivalence'] for x in data.values()),
    matched_baselines_not_cross_condition=True,resident_sunk_initialization_removed_from_primary_score=True,physical_plan_equivalence_verified_for_reused_cold_baselines=True,raw_source_sha256=sha(Path(__file__)),new_physics_or_rebuilt_binary=False,
    feedback_hardware_cost_included=False,paired_prefixes_not_independent_repeats=True,seed_scope='7 primary; 11 anchor only',
    performance_scope='fixed-context pretrained GPT2 layer0, architectural GPU timing, actual PIM transactions; controlled prior error',
    oracle_theory_max_difference=max([abs(x['difference']) for x in theory if x['policy']=='two_stage_oracle'] or [0]))
 if not a.partial and len(data)!=len(plan['cases']):raise ValueError('coverage')
 dump(dest/'validation.json',report)
 if not a.partial:plot(dest,summaries,prefixes)
 print(json.dumps(report,indent=2))
def plot(dest,rows,prefixes):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 matplotlib.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 exports=[]
 def save(fig,name):
  fig.canvas.draw()
  for ext in ['png','svg','pdf']:
   p=dest/(name+'.'+ext);fig.savefig(p,dpi=600,bbox_inches='tight');exports.append(dict(path=p.name,sha256=sha(p)))
  plt.close(fig)
 colors={'online':'#6C8FB1','online_freeze':'#4A8F87','probe_freeze':'#D59B6B','two_stage_oracle':'#A59AC0','two_stage_observed':'#7A6F97'}
 titles=[('anchor','B8 / C128 / bias -99% / R32'),('crossover','B8 / C512 / bias +20% / R128'),
         ('long','B8 / C1024 / bias +80% / R64'),('large','B32 / C1024 / bias +80% / R32')]
 fig,axes=plt.subplots(2,2,figsize=(7.2,5.4),layout='constrained')
 for ax,(stage,title) in zip(axes.flat,titles):
  selected=[x for x in rows if x['stage']==stage and x['seed']==7 and x['policy'] not in ['paise_paper_static','paise_resident_static'] and x['speedup_vs_PAISE_total'] is not None]
  labels=[x['policy'].replace('two_stage_','extra ').replace('probe_freeze','normal probe').replace('online_freeze','online freeze')+(f" {x['epsilon']:.0%}" if x['policy'] not in ['online'] else '') for x in selected]
  yy=[x['speedup_vs_PAISE_total'] for x in selected]
  ax.barh(range(len(yy)),yy,color=[colors[x['policy']] for x in selected],height=.65)
  ax.set_yticks(range(len(yy)),labels);ax.invert_yaxis();ax.axvline(1,color='.4',ls='--',lw=.8)
  ax.set(title=title,xlabel='PAISE total time / method total time')
  ax.set_xlim(0,max([1]+yy)*1.18)
  for i,y in enumerate(yy):ax.text(y+.015,i,f'{y:.3f}x',va='center',fontsize=7)
 fig.suptitle('Matched comparison with resident Algorithm1 baseline\nSame setup and normal task count; extra calibration included',fontsize=9)
 save(fig,'matched-speedups')
 selected=[x for x in rows if x['stage']=='long' and x['seed']==7 and x['status']=='passed']
 fig,ax=plt.subplots(figsize=(7.2,3.4),layout='constrained');left=[0.]*len(selected)
 for k,label,color in [('initialization_ms','Initialization','#D8DDE2'),('warmup_ms','Common warmup','#B5BFCA'),
                       ('extra_calibration_ms','Extra calibration','#D59B6B'),('evaluation_ms','64 normal tasks','#6C8FB1')]:
  values=[x[k] for x in selected];ax.barh(range(len(selected)),values,left=left,label=label,color=color)
  left=[a+b for a,b in zip(left,values)]
 labels=[x['policy'].replace('paise_paper_static','PAISE Algorithm1').replace('two_stage_','extra ').replace('probe_freeze','normal probe')+(f" {x['epsilon']:.0%}" if x['policy'] not in ['online','paise_paper_static'] else '') for x in selected]
 ax.set_yticks(range(len(selected)),labels);ax.invert_yaxis();ax.set(xlabel='Simulated complete batch time (ms)',title='B8 / C1024 / bias +80% / 64 normal tasks')
 ax.legend(ncols=4,loc='upper center',bbox_to_anchor=(.5,1.24),fontsize=6)
 save(fig,'long-context-costs')
 fig,ax=plt.subplots(figsize=(7.2,3.4),layout='constrained')
 for policy,eps,label in [('online',.2,'Original online'),('probe_freeze',.2,'Normal probe 20%'),
   ('two_stage_oracle',.01,'Extra oracle 1%'),('two_stage_oracle',.05,'Extra oracle 5%'),
   ('two_stage_oracle',.2,'Extra oracle 20%'),('two_stage_observed',.2,'Extra observed 20%')]:
  selected=sorted([x for x in prefixes if x['batch']==8 and x['context']==1024 and x['seed']==7 and x['bias']==.8 and x['policy']==policy and x['epsilon']==eps and x['speedup_vs_PAISE_total'] is not None],key=lambda x:x['normal_tasks'])
  if selected:ax.plot([x['normal_tasks'] for x in selected],[x['speedup_vs_PAISE_total'] for x in selected],marker='o',lw=1,label=label)
 ax.axhline(1,color='.5',ls='--',lw=.8);ax.set(xticks=[32,64],xlabel='Normal tasks (physical prefixes of the 64-task run)',
  ylabel='PAISE total time / method total time',title='B8 / C1024 / bias +80%; full calibration cost at each endpoint')
 ax.legend(ncols=2,fontsize=6)
 save(fig,'workload-prefix-speedups')
 dump(dest/'figure-exports.json',exports)
 dump(dest/'figure-contract.json',dict(conclusion='Speedup depends on corrected placement and calibration cost; batch/context size alone is insufficient',
  evidence='all registered actual cases and matched actual Algorithm1 baselines; no missing/censored speedups',archetype='quantitative grid',
  backend='Python/matplotlib only',n='one fresh actual process per condition; seed11 separate anchor check, no statistical CI',
  exports='183mm width, editable SVG/PDF, 600dpi PNG',source_data='summary.csv',not_original_paper_hardware_reproduction=True))
if __name__=='__main__':main()
