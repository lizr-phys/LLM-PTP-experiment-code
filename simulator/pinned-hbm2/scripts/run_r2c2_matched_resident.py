#!/usr/bin/env python3
"""One registered resident-baseline fairness control, after the existing max2 queue."""
import json,os,pathlib,signal,subprocess,time,csv
from run_r2c2_matched import ROOT,PY,sha,dump,stamp,available,rss
def execute(out,c,runtime,before):
 cell=out/'cases'/c['name']
 if cell.exists():
  e=json.loads((cell/'execution.json').read_text())
  if e.get('exit_code')!=0 or e.get('runtime')!=runtime:raise ValueError('preserve incomplete attempt '+c['name'])
  for n,h in e['output_sha256'].items():
   if sha(cell/n)!=h:raise ValueError('changed result '+c['name'])
  return dict(case=c['name'],status=json.loads((cell/'result.json').read_text())['status'],reused=True)
 cell.mkdir();inp=before['inputs'][str(c['seed'])];reference=before['references'][f"b{c['batch']}-c{c['context']}-p1024"]
 if sha(inp['path'])!=inp['sha256'] or sha(reference['path'])!=reference['sha256']:raise ValueError('input or reference changed')
 extra=c['policy'].startswith('two_stage')
 config='r2c2_matched_resident.py'
 cmd=[str(ROOT/'vendor/gem5-pim/build/X86/gem5.opt'),'--outdir='+str(cell/'m5out'),str(ROOT/'configs/gem5'/config),
  '--root',str(ROOT),'--input',inp['path'],'--reference',reference['path'],'--output',str(cell)]
 for k in ('policy','batch','context','capacity','seed','samples','bias','epsilon'):cmd+=['--'+k,str(c[k])]
 cmd+=['--max-calibration','64'] if extra else ['--max-probes','64']
 if available()<1400*1024**2:raise RuntimeError('memory before launch')
 rec=dict(started_at=stamp(),argv=cmd,cwd=str(ROOT),case=c,runtime=runtime,exit_code=None,
  input_sha256=inp['sha256'],reference_sha256=reference['sha256'],training_reference_seed=reference['training_seed'],
  cache_qualification_sha256=before['cache_qualification_sha256'],host_timeout_seconds=14400)
 env={**os.environ,'PAISE_DLA_PROFILE_CACHE':before['cache'],'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'}
 start=time.monotonic();peak=0;outcome='completed'
 with (cell/'stdout.log').open('wb') as log,(cell/'memory.csv').open('w',newline='') as mf:
  w=csv.writer(mf);w.writerow(['wall_seconds','rss_bytes','available_bytes'])
  proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
  rec['pid']=proc.pid;dump(cell/'execution.json',rec)
  while proc.poll() is None:
   elapsed=time.monotonic()-start;mem=available();resident=rss(proc.pid);peak=max(peak,resident)
   w.writerow([round(elapsed,2),resident,mem]);mf.flush()
   if elapsed>14400 or resident>3.8*1024**3 or mem<512*1024**2:
    outcome='resource_guard';os.killpg(proc.pid,signal.SIGTERM)
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    break
   time.sleep(2)
  rc=proc.wait()
 names=['result.json','runtime-result-before-policy-label.json','paper-decisions.json','observations.csv','steps.csv','events.jsonl','theory-before-sampling.json','m5out/dla-cache-audit.json','m5out/stats.txt']
 rec.update(exit_code=rc,outcome=outcome,ended_at=stamp(),wall_seconds=time.monotonic()-start,peak_rss_bytes=peak,
  output_sha256={n:sha(cell/n) for n in names if (cell/n).is_file()})
 dump(cell/'execution.json',rec)
 if rc:raise RuntimeError('case failed '+c['name'])
 result=json.loads((cell/'result.json').read_text())
 if result['total_ticks']!=result['exclusive_sum_ticks']:raise ValueError('time closure')
 print('CASE_COMPLETE',c['name'],result['status'],round(rec['wall_seconds']),flush=True)
 return dict(case=c['name'],status=result['status'],wall_seconds=rec['wall_seconds'])

def main():
 out=ROOT/'results/r2c2-matched-20261104'
 c=dict(name='b8-c1024-s7-d20-paper-resident-e2000-r32',stage='negative-control',policy='paper',batch=8,context=1024,capacity=1024,bias=.2,epsilon=.2,samples=32,seed=7,priority=0)
 p=out/'resident-extension-plan.json'
 if p.exists():raise ValueError('never overwrite extension registration')
 dump(p,dict(registered_at=stamp(),cases=[c],reason='initialization is already paid for all resident-KV methods; remove sunk setup from placement score, keep full actual timing',
  original_21_cases_unchanged=True,trigger='only this group may differ between cold and resident Algorithm1 plans; independently registered before its outcomes',
  stage='waiting for original max2 queue to finish',counts_as_one_extra_actual_run=True))
 runtime=json.loads((out/'runtime.json').read_text())
 extra=['src/paise/r2c2_matched_resident.py','configs/gem5/r2c2_matched_resident.py','scripts/run_r2c2_matched_resident.py']
 runtime.update({n:sha(ROOT/n) for n in extra});dump(out/'resident-extension-runtime.json',runtime)
 while True:
  status=json.loads((out/'collector-remaining.json').read_text())['status'] if (out/'collector-remaining.json').exists() else 'pending'
  if status=='passed':break
  if status=='failed':raise RuntimeError('original queue failed; preserve all data before running correction')
  time.sleep(5)
 for n,h in runtime.items():
  if sha(ROOT/n)!=h:raise ValueError('frozen runtime changed '+n)
 before=json.loads((out/'provenance-before.json').read_text())
 result=execute(out,c,runtime,before)
 dump(out/'collector-resident-extension.json',dict(status='passed',completed=1,done=[result],at=stamp()))
if __name__=='__main__':main()
