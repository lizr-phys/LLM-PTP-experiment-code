#!/usr/bin/env python3
"""Same physical control protocol, with safe early B4 sampling on qualified prefixes."""
import argparse,ast,concurrent.futures as cf,csv,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_r2c2_closedloop as base

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--primary',required=True);a=parser.parse_args()
 out=Path(a.output).resolve();primary=Path(a.primary).resolve();inputs=ROOT/'results/r2c2-closedloop-20261029/inputs'
 if not out.is_relative_to(ROOT/'results') or not primary.is_relative_to(ROOT/'results'):raise ValueError('Project results only')
 if out.exists():raise ValueError('Do not overwrite or resume unfinished evidence')
 out.mkdir();cache=ROOT/'results/r2c2-closedloop-cache-validation-20261029/profiles';os.environ['PAISE_DLA_PROFILE_CACHE']=str(cache)
 cases=[dict(name=f'b{b}-c{c}',batch=b,context=c,capacity=1024,seed=7,mode='fixed',samples=80,bias=-.99,lambda_value=.8,growth=False) for b in [4,8,16,32] for c in [128,512,1024]]
 guard=base.guards()
 for n in ['configs/gem5/r2c2_stability_control.py','scripts/dla_profile_cache.py','scripts/run_r2c2_stability_control_pipeline.py']:guard[n]=base.sha(ROOT/n)
 meta=json.loads((inputs/'inputs.json').read_text())
 for r in meta:
  if base.sha(r['path'])!=r['sha256']:raise ValueError('Input changed')
 plan=dict(registered_at=base.stamp(),cases=cases,primary=str(primary),window=8,hold=8,epsilon=.01,lambdas=[i/100 for i in range(70,91)],bias=-.99,
  physical_processes=12,paired_parameter_conditions=252,operator_endpoints=504,samples_per_process=80,maximum_workers=2,timeout_seconds=7200,
  scope='Fixed-PIM estimator control, distinct from closed-loop placement',shared_actual_stream=True,online_shadow_updates=True,independent_hardware_replicates=False,
  primary_must_pass_before_sampling=False,matching_fixed_prefix_must_pass_before_sampling=True,
  scheduling_amendment='B4 may run sequentially alongside primary only while primary active batches are below16; otherwise wait for primary pass. Other9 geometries wait for complete primary.',
  estimator_and_physical_protocol_changed=False,period_forecast_required_before_execution=True,
  worker_rule='After primary passes use2 only if2*(largest primary fixed peakRSS+512MiB)+1GiB fits available memory; otherwise1')
 base.dump(out/'plan.json',plan);base.dump(out/'provenance-before.json',dict(at=base.stamp(),guard=guard,inputs=meta,primary_plan_sha256=None,
  primary_plan_hash_checked_before_each_execution=True,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
 rows=[]
 for c in cases:
  for l in plan['lambdas']:
   k=max(1,math.ceil(math.log(.01/.99)/math.log(l)-1e-12))+7
   for op in ['AS','AV']:rows.append(dict(batch=c['batch'],context=c['context'],capacity=1024,operator=op,lambda_value=l,ideal_confirmed_update=k,ideal_confirmed_observation=k+7,epsilon=.01,hold=8,window=8,bias=-.99))
 with (out/'theory-preregistered.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 node=next(n for n in ast.walk(ast.parse((ROOT/'scripts/run_r2c2_closedloop.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='execute')
 source=ast.unparse(node).replace('configs/gem5/r2c2_closedloop.py','configs/gem5/r2c2_stability_control.py').replace('2400','7200')
 ns=dict(vars(base),out=out,inputs=inputs);exec(compile(source,'<same-control-pipelined-execute>','exec'),ns)
 finished=[];failed=[]
 def state():
  try:return json.loads((primary/'study.json').read_text())['status']
  except (OSError,json.JSONDecodeError):return 'running'
 def save(status='running',phase=None):base.dump(out/'study.json',dict(status=status,phase=phase,planned=12,completed=len(finished),finished=sorted(finished),failures=failed,at=base.stamp()))
 def prefix(c):return primary/'cases'/f"scale-b{c['batch']}-c{c['context']}-s7-l80-e-99-fixed"
 def primary_large_active():
  for f in Path('/proc').glob('[0-9]*/cmdline'):
   try:s=f.read_bytes().replace(b'\0',b' ').decode()
   except (OSError,UnicodeError):continue
   if 'gem5.opt --outdir='+str(primary) in s and any('--batch '+str(b)+' ' in s for b in [16,32]):return True
  return False
 def wait_ready(c):
  while True:
   if state()=='incomplete':raise ValueError('Primary incomplete; preserve control evidence')
   prior=prefix(c);receipt=prior/'execution.json';forecast=out/'period-forecasts'/(c['name']+'.json')
   ready=receipt.exists() and json.loads(receipt.read_text()).get('exit_code')==0 and forecast.exists()
   if ready and (state()=='passed' or (c['batch']==4 and not primary_large_active() and base.avail()>2*1024**3)):return
   save(phase='waiting_for_qualified_prefix_or_host_capacity');time.sleep(10)
 def execute(c):
  wait_ready(c);prior=prefix(c);r=json.loads((prior/'result.json').read_text());pe=json.loads((prior/'execution.json').read_text())
  if r['status']!='passed' or base.sha(prior/'result.json')!=pe['result_sha256'] or any(r['resources'][op].get('pim')!=32 for op in ['AS','AV']):raise ValueError('Unqualified physical prefix')
  refs=json.loads((primary/'references.json').read_text());key=f"b{c['batch']}-c{c['context']}-p1024";reference=Path(refs[key])
  re=json.loads((reference.parent/'execution.json').read_text())
  if re.get('exit_code')!=0 or base.sha(reference)!=re['result_sha256']:raise ValueError('Unqualified calibration')
  save(phase='sampling_fixed_PIM');result=ns['execute']('cases/'+c['name'],c,reference);cell=out/'cases'/c['name']
  rec=json.loads((cell/'execution.json').read_text())
  if result['status']!='passed' or rec.get('exit_code')!=0:raise ValueError('Physical control failed')
  summary=json.loads((cell/'shadow-summary.json').read_text())
  if summary['completed_observations']!=80 or summary['online_states']!=42:raise ValueError('Observer coverage')
  for f in ['shadow-feedback.csv','shadow-summary.json','shadow-theory-before-sampling.json']:rec[f.replace('.','_')+'_sha256']=base.sha(cell/f)
  rec.update(dla_cache_audit_sha256=base.sha(cell/'m5out/dla-cache-audit.json'),environment=dict(PAISE_DLA_PROFILE_CACHE=str(cache)),
   host_timeout_seconds=7200,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),primary_plan_sha256=base.sha(primary/'plan.json'))
  base.dump(cell/'execution.json',rec);checks={}
  for name in ['observations.csv','steps.csv','events.jsonl']:
   target=(prior/name).read_text().splitlines();actual=(cell/name).read_text().splitlines();checks[name]=target==actual[:len(target)]
  base.dump(cell/'prefix-equivalence.json',dict(status='passed' if all(checks.values()) else 'failed',source=str(prior),checks=checks))
  if not all(checks.values()):raise ValueError('Observer changed actual execution')
  return c['name']
 save(phase='early_B4')
 for c in cases[:3]:
  try:finished.append(execute(c))
  except Exception as ex:failed.append(dict(case=c['name'],error=str(ex)))
  save(phase='early_B4')
 while state()!='passed':
  if state()=='incomplete':save('incomplete','primary_failed');raise RuntimeError('Primary incomplete')
  save(phase='waiting_for_primary_completion');time.sleep(10)
 peaks=[json.loads((prefix(c)/'execution.json').read_text())['peak_rss_bytes'] for c in cases]
 available=base.avail();workers=2 if 2*(max(peaks)+512*1024**2)+1024**3<available else 1
 base.dump(out/'resource-selection.json',dict(at=base.stamp(),workers=workers,primary_max_peak_rss_bytes=max(peaks),available_bytes=available,early_B4_workers=1,rule=plan['worker_rule']))
 with cf.ThreadPoolExecutor(max_workers=workers) as pool:
  pending={pool.submit(execute,c):c for c in cases[3:]}
  for future in cf.as_completed(pending):
   c=pending[future]
   try:finished.append(future.result())
   except Exception as ex:failed.append(dict(case=c['name'],error=str(ex)))
   save(phase='remaining_geometries')
 changed=[n for n,h in guard.items() if base.sha(ROOT/n)!=h];status='passed' if len(finished)==12 and not failed and not changed else 'incomplete'
 save(status,'finished');base.dump(out/'validation-summary.json',dict(status=status,changed_runtime_files=changed,completed=len(finished),planned=12))
 if status!='passed':raise RuntimeError('Control incomplete')
if __name__=='__main__':main()
