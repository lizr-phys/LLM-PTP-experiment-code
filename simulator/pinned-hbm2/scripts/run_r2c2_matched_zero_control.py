#!/usr/bin/env python3
"""Two preregistered zero-error controls after the original max2 queues."""
import json,os,time,concurrent.futures as cf
from run_r2c2_matched import ROOT,PY,sha,dump,stamp,execute as normal_execute
from run_r2c2_matched_resident import execute as resident_execute
def main():
 out=ROOT/'results/r2c2-matched-20261104';p=out/'zero-control-plan.json'
 if p.exists():raise ValueError('registered already')
 cases=[dict(name='b8-c1024-s7-d0-'+policy+'-e2000-r32',stage='zero-control',policy='paper' if policy=='paper-resident' else policy,
  batch=8,context=1024,capacity=1024,bias=0.,epsilon=.2,samples=32,seed=7,priority=0) for policy in ['paper-resident','probe_freeze']]
 dump(p,dict(registered_at=stamp(),cases=cases,reason='zero-error control to avoid attributing an injected-bias correction to a universal scale benefit',
  original_21_conditions_unchanged=True,run_after_resident_queue=True))
 runtime=json.loads((out/'runtime.json').read_text())
 for n in ['src/paise/r2c2_matched_resident.py','configs/gem5/r2c2_matched_resident.py','scripts/run_r2c2_matched_resident.py','scripts/run_r2c2_matched_zero_control.py']:runtime[n]=sha(ROOT/n)
 dump(out/'zero-control-runtime.json',runtime)
 while True:
  statuses=[]
  for stage in ['remaining','resident-extension']:
   f=out/('collector-'+stage+'.json');statuses.append(json.loads(f.read_text())['status'] if f.exists() else 'pending')
  if 'failed' in statuses:raise RuntimeError('main queue failed')
  if all(s=='passed' for s in statuses):break
  time.sleep(5)
 for n,h in runtime.items():
  if sha(ROOT/n)!=h:raise ValueError('runtime changed '+n)
 before=json.loads((out/'provenance-before.json').read_text());done=[]
 with cf.ThreadPoolExecutor(max_workers=2) as pool:
  jobs={pool.submit(resident_execute if c['policy']=='paper' else normal_execute,out,c,runtime,before):c for c in cases}
  for f in cf.as_completed(jobs):done.append(f.result())
 dump(out/'collector-zero-control.json',dict(status='passed',completed=2,done=done,at=stamp()))
if __name__=='__main__':main()
