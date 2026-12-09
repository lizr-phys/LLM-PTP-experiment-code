#!/usr/bin/env python3
"""Frozen matched-policy campaign; no original experimental files are modified."""
import argparse,concurrent.futures as cf,csv,json,os,pathlib,signal,subprocess,time
from run_r2c2_epsilon_pilot import ROOT,PY,sha,dump,stamp,available,rss
RUNTIME=['src/paise/r2c2_matched.py','configs/gem5/r2c2_matched.py','scripts/run_r2c2_matched.py',
 'tests/test_r2c2_matched.py','src/paise/r2c2_epsilon.py','configs/gem5/r2c2_epsilon.py',
 'src/paise/r2c2_closedloop.py','src/paise/r2c2_feedback.py','src/paise/paper.py','src/paise/scheduler.py']
def make_cases():
 rows=[]
 def add(stage,policy,b=8,c=1024,bias=.8,eps=.2,n=64,seed=7,priority=50):
  name=f'b{b}-c{c}-s{seed}-d{round(bias*100)}-{policy}-e{round(eps*10000)}-r{n}'
  rows.append(dict(name=name,stage=stage,policy=policy,batch=b,context=c,capacity=1024,
    bias=bias,epsilon=eps,samples=n,seed=seed,priority=priority))
 for seed in [7,11]:
  add('anchor','paper',c=128,bias=-.99,n=32,seed=seed,priority=10)
  add('anchor','online_freeze',c=128,bias=-.99,n=32,seed=seed,priority=10)
 add('anchor','online',c=128,bias=-.99,n=32,priority=10)
 for policy in ['probe_freeze','paper','online']:
  add('large',policy,b=32,n=32,priority=0 if policy=='probe_freeze' else 1)
 for policy in ['paper','online','probe_freeze']:
  add('long',policy,priority=20)
 for eps in [.01,.05,.2]:add('long','two_stage_oracle',eps=eps,priority=30)
 add('long','two_stage_observed',priority=30)
 for policy in ['paper','online']:add('negative-control',policy,bias=.2,n=32,priority=15)
 for policy in ['paper','online']:add('crossover',policy,c=512,bias=.2,n=128,priority=40)
 for eps in [.01,.2]:add('crossover','probe_freeze',c=512,bias=.2,eps=eps,n=128,priority=40)
 return rows
def prepare(out):
 if out.exists() or not out.is_relative_to(ROOT/'results'):raise ValueError('fresh project results directory required')
 out.mkdir(parents=True);(out/'cases').mkdir()
 before=json.loads((ROOT/'results/r2c2-epsilon-pilot-20261103/provenance-before.json').read_text())
 bad=[n for n,h in before['original_runtime_sha256'].items() if sha(ROOT/n)!=h]
 if bad:raise ValueError('original physics changed '+str(bad))
 refs=json.loads((ROOT/'results/r2c2-closedloop-v4-20261030/references.json').read_text())
 fixture_root=ROOT/'results/r2c2-closedloop-20261029/inputs'
 cache=ROOT/'results/r2c2-closedloop-cache-validation-20261029/profiles'
 qual=json.loads((cache.parent/'qualification.json').read_text())
 if qual['status']!='passed':raise ValueError('unqualified DLA cache')
 for n,h in qual['source_sha256'].items():
  if sha(ROOT/n)!=h:raise ValueError('DLA source changed '+n)
 inputs={str(seed):dict(path=str(fixture_root/f'seed{seed}.npz'),sha256=sha(fixture_root/f'seed{seed}.npz')) for seed in [7,11]}
 references={}
 for c in make_cases():
  key=f"b{c['batch']}-c{c['context']}-p1024"
  p=pathlib.Path(refs[key]);data=json.loads(p.read_text())
  if data['status']!='passed' or data['hardware_sha256']!=sha(ROOT/'configs/hardware/gpu_trace_512.json'):raise ValueError('reference admission')
  references[key]=dict(path=str(p),sha256=sha(p),training_seed=data['seed'],means_ticks=data['means_ticks'])
 plan=dict(registered_at=stamp(),client_date='2026-11-04',purpose='matched PAISE/old online/epsilon improvement; conditional theory validation, not guaranteed speedup',
  cases=make_cases(),workers=2,hardware='unchanged gpu_trace_512/Scheme9',
  causal_controls='same input, full-cost prior, resident KV, initialization, 8 PIM warmups, numerical precision and task count within each matched comparison',
  primary_speedup='actual same-condition PAISE total ticks / candidate total ticks',
  secondary_speedup='PAISE normal-fragment ticks / (candidate extra-calibration + normal-fragment ticks)',
  no_cross_condition_ratio_multiplication=True,lambda_value=.8,window=8,hold=8,
  original_online='greedy normal-work feedback only; no feedback from GPU or warmup',
  online_freeze='original online plus per-operator past-only freeze; no forced probes',
  probe_freeze='only initially GPU-selected operators receive bounded PIM probes replacing useful normal operators; all actual costs counted once',
  two_stage='old explicit extra-calibration mechanism retained and separately reported; 64 common followup tasks',
  epsilon_source='pre-existing candidate set; 1%,5%,20% for costly long-context mechanism; 1%,20% for normal-work crossover',
  initial_bias='-99% anchor, +20% correct-choice control and crossover, +80% high-overestimate stress at long context; controlled priors, not measured natural error distribution',
  full_cost_split='stress service and DLA components with same factor; their sum is exactly shared full-cost prior, including -99%',
  no_author_empirical_coefficients=True,paper_scope='actual Algorithm1 formula with model coefficients, shared residency; not original full-system reproduction',
  scale_scope='C128/512/1024 and B8/32 on pretrained GPT2 layer0; C1024 is model/context limit, not arbitrary long LLM context',
  seed_scope='seed7 primary; seed11 anchor confirmation with same independent seed7 training timing model',
  not_modeled='feedback/scheduler hardware execution overhead; count calls and report breakeven, do not invent nanoseconds',
  extension_rule='finish the 21 registered actual cases; only expand if an execution/coverage anomaly requires pre-registered recovery, keep failures',
  no_new_hardware_mapping_precision_or_versions=True)
 dump(out/'plan.json',plan);dump(out/'runtime.json',{n:sha(ROOT/n) for n in RUNTIME})
 dump(out/'provenance-before.json',dict(at=stamp(),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
  git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True).splitlines(),
  original_runtime_sha256=before['original_runtime_sha256'],inputs=inputs,references=references,
  cache=str(cache),cache_qualification_sha256=sha(cache.parent/'qualification.json'),
  boot_id=(pathlib.Path('/proc/sys/kernel/random/boot_id')).read_text().strip()))
 print('PREPARED',out,len(plan['cases']),flush=True)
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
 config='r2c2_epsilon.py' if extra else 'r2c2_matched.py'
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
 names=['result.json','paper-decisions.json','observations.csv','steps.csv','events.jsonl','theory-before-sampling.json','m5out/dla-cache-audit.json','m5out/stats.txt']
 rec.update(exit_code=rc,outcome=outcome,ended_at=stamp(),wall_seconds=time.monotonic()-start,peak_rss_bytes=peak,
  output_sha256={n:sha(cell/n) for n in names if (cell/n).is_file()})
 dump(cell/'execution.json',rec)
 if rc:raise RuntimeError('case failed '+c['name'])
 result=json.loads((cell/'result.json').read_text())
 if result['total_ticks']!=result['exclusive_sum_ticks']:raise ValueError('time closure')
 print('CASE_COMPLETE',c['name'],result['status'],round(rec['wall_seconds']),flush=True)
 return dict(case=c['name'],status=result['status'],wall_seconds=rec['wall_seconds'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True)
 p.add_argument('--stage',choices=['prepare','smoke','remaining','all'],required=True);a=p.parse_args();out=a.output.resolve()
 if a.stage=='prepare':prepare(out);return
 if not out.is_relative_to(ROOT/'results'):raise ValueError('project scope')
 before=json.loads((out/'provenance-before.json').read_text());runtime=json.loads((out/'runtime.json').read_text())
 for n,h in runtime.items():
  if sha(ROOT/n)!=h:raise ValueError('frozen runtime changed '+n)
 for n,h in before['original_runtime_sha256'].items():
  if sha(ROOT/n)!=h:raise ValueError('original physics changed '+n)
 plan=json.loads((out/'plan.json').read_text())
 cases=plan['cases']
 smoke=[c for c in cases if c['stage']=='anchor' and c['seed']==7 and c['policy'] in ['paper','online_freeze']]
 if a.stage=='smoke':cases=smoke
 elif a.stage=='remaining':cases=[c for c in cases if c not in smoke]
 cases=sorted(cases,key=lambda c:c['priority'])
 done=[];failures=[]
 def save(status):dump(out/('collector-'+a.stage+'.json'),dict(status=status,at=stamp(),planned=len(cases),completed=len(done),done=done,failures=failures))
 save('running')
 with cf.ThreadPoolExecutor(max_workers=2) as pool:
  jobs={pool.submit(execute,out,c,runtime,before):c for c in cases}
  for f in cf.as_completed(jobs):
   try:done.append(f.result())
   except Exception as e:failures.append(dict(case=jobs[f]['name'],error=str(e)));print('CASE_FAILED',jobs[f]['name'],repr(e),flush=True)
   save('running')
 save('passed' if len(done)==len(cases) and not failures else 'failed')
 if failures:raise RuntimeError(str(failures))
if __name__=='__main__':main()
