#!/usr/bin/env python3
"""Disjoint B4 work while the primary is still calibrating larger geometries."""
import argparse,ast,concurrent.futures as cf,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_r2c2_closedloop as base

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
 out=Path(a.output).resolve();plan=json.loads((out/'plan.json').read_text())
 frozen=json.loads((out/'provenance-before.json').read_text())['guard']
 for f,h in frozen.items():
  if base.sha(ROOT/f)!=h:raise ValueError('Frozen source changed')
 refs=json.loads((out/'references.json').read_text());inputs=ROOT/'results/r2c2-closedloop-20261029/inputs'
 previous=json.loads((out/'ready-b4-launch.json').read_text())['pid']
 while Path(f'/proc/{previous}/cmdline').exists():
  if b'scripts/run_r2c2_scale_ready_queue.py' not in Path(f'/proc/{previous}/cmdline').read_bytes():break
  time.sleep(5)
 primary_pid=json.loads((out/'launch.json').read_text())['pid']
 cases=[c for c in plan['cases'] if c['tag']=='scale' and c['batch']==4 and not (out/'cases'/c['name']/'execution.json').exists()]
 cache=ROOT/'results/r2c2-closedloop-cache-validation-20261029/profiles';os.environ['PAISE_DLA_PROFILE_CACHE']=str(cache)
 def primary_has_strategy_or_b32():
  for f in Path('/proc').glob('[0-9]*/cmdline'):
   try:s=f.read_bytes().replace(b'\0',b' ').decode()
   except (OSError,UnicodeError):continue
   try:parent=int((f.parent/'stat').read_text().split(') ',1)[1].split()[1])
   except (OSError,ValueError):continue
   if parent==primary_pid and 'gem5.opt --outdir='+str(out) in s and ('/cases/' in s or '--batch 32 ' in s):return True
  return False
 if primary_has_strategy_or_b32():raise RuntimeError('Unsafe primary phase')
 amendment=dict(registered_at=base.stamp(),source_sha256=base.sha(Path(__file__)),
  rule='Two additional B4 workers only during larger-reference calibration; stop new launches if primary strategy or B32 starts; require2GiB available before each launch',
  maximum_total_host_simulators=4,changes_simulated_hardware=False,changes_numeric_or_timing_rules=False,
  available_bytes=base.avail(),qualified_reference_keys=sorted(refs),case_names=[c['name'] for c in cases],
  parent_adopts_existing_completed_receipts=True,duplicate_strategy_runs=False,
  prior_queue_conservative_phase_detection_preserved=True,primary_pid_observed=primary_pid)
 statefile=out/'ready-b4-queue-v2.json'
 if statefile.exists():raise ValueError('Queue already registered')
 base.dump(statefile,dict(**amendment,status='running',completed=[],failures=[]))
 node=next(n for n in ast.walk(ast.parse((ROOT/'scripts/run_r2c2_closedloop.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='execute')
 source=ast.unparse(node).replace('configs/gem5/r2c2_closedloop.py','configs/gem5/r2c2_closedloop_cached.py').replace('2400','14400')
 ns=dict(vars(base),out=out,inputs=inputs);exec(compile(source,'<qualified-ready-b4-execute>','exec'),ns)
 def run(c):
  if primary_has_strategy_or_b32():return dict(name=c['name'],status='deferred_to_primary')
  while base.avail()<2*1024**3:
   time.sleep(5)
   if primary_has_strategy_or_b32():return dict(name=c['name'],status='deferred_to_primary')
  cell=out/'cases'/c['name']
  if (cell/'execution.json').exists():raise RuntimeError('Case already owned')
  key=f"b4-c{c['context']}-p1024";ref=Path(refs[key]);r=json.loads(ref.read_text());e=json.loads((ref.parent/'execution.json').read_text())
  if r['status']!='passed' or e.get('exit_code')!=0 or base.sha(ref)!=e['result_sha256']:raise ValueError('Reference not qualified')
  result=ns['execute']('cases/'+c['name'],c,ref)
  rec=json.loads((cell/'execution.json').read_text());audit=cell/'m5out/dla-cache-audit.json'
  if rec.get('exit_code')!=0 or result['status']!='passed':raise ValueError('Strategy did not pass')
  rec.update(dla_cache_audit_sha256=base.sha(audit),environment=dict(PAISE_DLA_PROFILE_CACHE=str(cache)),host_timeout_seconds=14400,
   resource_helper_source_sha256=amendment['source_sha256'])
  base.dump(cell/'execution.json',rec)
  return dict(name=c['name'],status='passed')
 completed=[];failed=[]
 with cf.ThreadPoolExecutor(max_workers=2) as pool:
  fs={pool.submit(run,c):c for c in cases}
  for f in cf.as_completed(fs):
   try:completed.append(f.result())
   except Exception as ex:failed.append(dict(name=fs[f]['name'],error=str(ex)))
   base.dump(statefile,dict(**amendment,status='running',completed=completed,failures=failed))
 changed=[f for f,h in frozen.items() if base.sha(ROOT/f)!=h]
 base.dump(statefile,dict(**amendment,status='passed' if not failed and not changed else 'failed',completed=completed,failures=failed,changed_sources=changed,ended_at=base.stamp()))
 if failed or changed:raise RuntimeError('Ready queue failed')
if __name__=='__main__':main()
