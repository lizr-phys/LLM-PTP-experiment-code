#!/usr/bin/env python3
"""Receipt-qualified restart after a VM reboot; never overwrite interrupted data."""
import argparse,ast,concurrent.futures as cf,csv,heapq,json,math,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_r2c2_closedloop as base

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--source-study',required=True);a=p.parse_args()
 out=Path(a.output).resolve();source=Path(a.source_study).resolve()
 if not out.is_relative_to(ROOT/'results') or not source.is_relative_to(ROOT/'results'):raise ValueError('Project results only')
 if out.exists():raise ValueError('Use a new recovery directory; do not overwrite any attempt')
 histories=[source]
 if (source/'plan.json').exists():histories.extend(Path(x) for x in json.loads((source/'plan.json').read_text()).get('source_studies',[]))
 histories.extend(ROOT/'results'/name for name in ['r2c2-closedloop-v3-20261029','r2c2-closedloop-v2-20261029','r2c2-closedloop-20261029'])
 histories=list(dict.fromkeys(histories))
 # A different boot invalidates prior PIDs. Never signal or infer an exit code from them.
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:s=f.read_bytes().replace(b'\0',b' ').decode()
  except (OSError,UnicodeError):continue
  if 'gem5.opt --outdir=' in s and any(str(h)+'/' in s for h in histories):raise ValueError('A prior simulator is still active')
 qualification=ROOT/'results/r2c2-closedloop-cache-validation-20261029/qualification.json'
 q=json.loads(qualification.read_text())
 if q['status']!='passed':raise ValueError('Cache not qualified')
 for n,h in q['source_sha256'].items():
  if base.sha(ROOT/n)!=h:raise ValueError('Cache-validation runtime changed')
 old=ROOT/'results/r2c2-closedloop-20261029';inputs=old/'inputs';meta=json.loads((inputs/'inputs.json').read_text())
 hashes={x['seed']:x['sha256'] for x in meta}
 for x in meta:
  if base.sha(x['path'])!=x['sha256']:raise ValueError('Input fixture changed')
 oldguard=json.loads((old/'provenance-before.json').read_text())['guard']
 for n,h in oldguard.items():
  if base.sha(ROOT/n)!=h:raise ValueError('Original physics changed')
 cache=qualification.parent/'profiles';os.environ['PAISE_DLA_PROFILE_CACHE']=str(cache)
 cases=base.make_cases(False);hwsha=base.sha(ROOT/'configs/hardware/gpu_trace_512.json')
 def evidence(cell,failed=False):
  try:
   rec=json.loads((cell/'execution.json').read_text());r=json.loads((cell/'result.json').read_text())
   status='calibration_precision_gate_failed' if failed else 'passed'
   if rec.get('exit_code')!=(1 if failed else 0) or r.get('status')!=status:return None
   if base.sha(cell/'result.json')!=rec.get('result_sha256'):return None
   for n in ['observations.csv','steps.csv','events.jsonl']:
    if base.sha(cell/n)!=rec.get(n.replace('.','_')+'_sha256'):return None
   if r['input_sha256']!=hashes[r['seed']] or r['hardware_sha256']!=hwsha:return None
   if 'r2c2_closedloop_cached.py' in ' '.join(rec['argv']):
    if base.sha(cell/'m5out/dla-cache-audit.json')!=rec.get('dla_cache_audit_sha256'):return None
   return r
  except (OSError,KeyError,ValueError):return None
 reuse={};interrupted=[]
 for c in cases:
  for h in histories:
   cell=h/'cases'/c['name'];r=evidence(cell)
   if r is None:continue
   if any(r[k]!=c[k] for k in ['batch','context','capacity','seed','mode','samples','growth','bias','lambda_value']):raise ValueError('Reuse parameter mismatch')
   reuse[c['name']]=dict(path=str(cell.resolve()),execution_sha256=base.sha(cell/'execution.json'),result_sha256=base.sha(cell/'result.json'));break
 for h in histories:
  for f in h.glob('*/*/execution.json'):
   rec=json.loads(f.read_text())
   if rec.get('exit_code') is None:
    raw=f.parent/'observations.csv'
    with raw.open() if raw.exists() else open(os.devnull) as stream:rows=max(0,sum(1 for _ in stream)-1)
    interrupted.append(dict(path=str(f.parent),prior_pid=rec.get('pid'),started_at=rec.get('started_at'),exit_code=None,exit_code_unavailable=True,raw_observation_rows=rows))
 def guard():
  g=base.guards()
  for n in ['scripts/dla_profile_cache.py','configs/gem5/r2c2_closedloop_cached.py','scripts/run_r2c2_closedloop_recover.py']:
   g[n]=base.sha(ROOT/n)
  g[str(qualification.relative_to(ROOT))]=base.sha(qualification);return g
 frozen=guard();out.mkdir();(out/'cases').mkdir()
 base.dump(out/'plan.json',dict(registered_at=base.stamp(),cases=cases,reference_geometry=sorted({(c['batch'],c['context'],c['capacity']) for c in cases}),
  reference_seed=7,reference_sample_levels=[40,160,1280],precision_gate=.002,window=8,hold=8,epsilon_relative_prediction=.01,
  source_studies=[str(x) for x in histories],source_plan_sha256=base.sha(source/'plan.json'),reused_qualified_cases=reuse,
  workers=2,host_timeout_seconds=14400,scientific_parameters_changed=False,
  sampling_policy='40 then fresh complete-period-balanced independent calibration, followed by160/1280; preserve failures',
  scheduling_change='Ready strategies precede unqualified larger calibration; host scheduling only',gpu_timing='architectural model',scope='pretrained GPT2 layer0 attention fragment'))
 base.dump(out/'provenance-before.json',dict(at=base.stamp(),guard=frozen,inputs=meta,base_runtime_guard=oldguard,
  git_head=base.subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
  git_status=base.subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),python=sys.version,
  libraries={n:__import__(n).__version__ for n in ['numpy','scipy','matplotlib']},boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()))
 base.dump(out/'interruption-evidence.json',dict(at=base.stamp(),reason='VM reboot observed; no prior simulator process active',
  current_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),interrupted_cells=interrupted,original_receipts_preserved=True,missing_exit_codes_not_invented=True))
 for c,r in reuse.items():(out/'cases'/c).symlink_to(r['path'],target_is_directory=True)
 exploratory=source/'reference-period-theory-before-finish.json'
 if exploratory.exists():(out/exploratory.name).write_bytes(exploratory.read_bytes())
 node=next(n for n in ast.walk(ast.parse((ROOT/'scripts/run_r2c2_closedloop.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='execute')
 text=ast.unparse(node).replace('configs/gem5/r2c2_closedloop.py','configs/gem5/r2c2_closedloop_cached.py').replace('2400','14400')
 ns=dict(vars(base),out=out,inputs=inputs);exec(compile(text,'<recovery-qualified-execute>','exec'),ns)
 def execute(name,cfg,reference=None):
  r=ns['execute'](name,cfg,reference);cell=out/name;rp=cell/'execution.json';rec=json.loads(rp.read_text())
  if rec.get('exit_code') in (0,1):
   audit=cell/'m5out/dla-cache-audit.json'
   if not audit.exists():raise ValueError('Missing deterministic-cost cache audit')
   rec.update(dla_cache_audit_sha256=base.sha(audit),environment=dict(PAISE_DLA_PROFILE_CACHE=str(cache)),host_timeout_seconds=14400,
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip());base.dump(rp,rec)
  return r
 refs={};done=[];failures=[];attempts=[]
 def reference_job(geo):
  b,c,cap=geo;key=f'b{b}-c{c}-p{cap}';candidates=[]
  for history in histories:
   f=history/'references.json'
   if f.exists():
    mapping=json.loads(f.read_text())
    if key in mapping:candidates.append(Path(mapping[key]).parent)
   for prefix in ['reference-attempts','reference-recovery','reference']:
    candidates.extend(sorted((history/prefix).glob(key+'*')))
  candidates=list(dict.fromkeys(candidates));required={json.loads((Path(reuse[x['name']]['path'])/'result.json').read_text())['reference_sha256'] for x in cases if x['name'] in reuse and (x['batch'],x['context'],x['capacity'])==geo}
  if len(required)>1:raise ValueError('Mixed prior references')
  for cell in candidates:
   r=evidence(cell)
   if r is not None and (not required or base.sha(cell/'result.json') in required):
    if (r['batch'],r['context'],r['capacity'])!=geo:raise ValueError('Reference geometry mismatch')
    return key,cell/'result.json',dict(reused=True,path=str(cell),samples=r['samples'])
  failed={r['samples']:(cell,r) for cell in candidates if (r:=evidence(cell,True)) is not None}
  attempted=set(failed);queue=[n for n in [40,160,1280] if n not in attempted];local=[]
  def align(cell):
   with (cell/'observations.csv').open() as f:data=list(csv.DictReader(f))
   periods={};means={}
   for op in ['AS','AV']:
    v=[int(x['actual_ticks']) for x in data if x['operator']==op]
    p=next((p for p in range(1,len(v)//3+1) if v[p:]==v[:-p]),None)
    if p is None:return None
    periods[op]=p;means[op]=sum(v[:p])/p
   combined=math.lcm(*periods.values());n=4*combined*math.ceil(40/(4*combined))
   if n in attempted or n in queue:return None
   folder=out/'period-calibration-plans';folder.mkdir(exist_ok=True)
   base.dump(folder/f'{key}-n{n}.json',dict(registered_at=base.stamp(),source=str(cell/'observations.csv'),source_sha256=base.sha(cell/'observations.csv'),
    periods=periods,lcm=combined,target_samples=n,target_quarter_length=n//4,predicted_mean_ticks=means,predicted_quarter_spread_if_stationary=0.,
    source_is_failed_calibration_not_formal_evaluation=True,fresh_independent_target_process=True,precision_gate=.002))
   return n
  for n,(cell,r) in sorted(failed.items(),reverse=True):
   local.append(dict(path=str(cell),samples=n,status=r['status'],reused_failed_evidence=True))
   target=align(cell)
   if target is not None:queue.insert(0,target);break
  cfg=dict(batch=b,context=c,capacity=cap,seed=7,mode='calibration',samples=40,bias=-.99,lambda_value=.8,growth=False)
  while queue:
   n=queue.pop(0)
   if n in attempted:continue
   attempted.add(n);cfg['samples']=n;name=f'reference-attempts/{key}-n{n}';r=execute(name,cfg)
   local.append(dict(path=str(out/name),samples=n,status=r['status'],reused_failed_evidence=False))
   if r['status']=='passed':return key,out/name/'result.json',dict(reused=False,path=str(out/name),samples=n,attempts=local)
   target=align(out/name)
   if target is not None:queue.insert(0,target)
  raise RuntimeError('Reference precision unresolved: '+key)
 queue=[];order=0
 for geo in sorted({(c['batch'],c['context'],c['capacity']) for c in cases}):heapq.heappush(queue,(2,order,'reference',geo));order+=1
 active={}
 def save(status='running'):
  base.dump(out/'references.json',refs);base.dump(out/'study.json',dict(status=status,planned=len(cases),completed=len(done),finished=sorted(done),
   reused_qualified_strategy_processes=len(reuse),new_strategy_processes=len([n for n in done if n not in reuse]),failures=failures,reference_attempts=attempts,at=base.stamp()))
 save()
 with cf.ThreadPoolExecutor(max_workers=2) as pool:
  while queue or active:
   while queue and len(active)<2:
    _,_,kind,item=heapq.heappop(queue)
    if kind=='reference':future=pool.submit(reference_job,item)
    elif item['name'] in reuse:future=pool.submit(lambda f:json.loads(f.read_text()),out/'cases'/item['name']/'result.json')
    else:
     key=f"b{item['batch']}-c{item['context']}-p{item['capacity']}";future=pool.submit(execute,'cases/'+item['name'],item,Path(refs[key]))
    active[future]=(kind,item)
   ready,_=cf.wait(active,return_when=cf.FIRST_COMPLETED)
   for future in ready:
    kind,item=active.pop(future)
    try:
     result=future.result()
     if kind=='reference':
      key,file,info=result;refs[key]=str(file);attempts.append(dict(key=key,**info))
      for cfg in cases:
       if (cfg['batch'],cfg['context'],cfg['capacity'])==item:heapq.heappush(queue,(0,order,'case',cfg));order+=1
     else:
      if result['status']!='passed':raise ValueError(result['status'])
      done.append(item['name'])
    except Exception as ex:failures.append(dict(kind=kind,item=item,error=str(ex)))
    save()
 changed={n:dict(before=h,after=guard().get(n)) for n,h in frozen.items() if guard().get(n)!=h}
 status='passed' if len(done)==len(cases) and not failures and not changed else 'incomplete';save(status)
 base.dump(out/'validation-summary.json',dict(status=status,completed=len(done),planned=len(cases),changed_runtime_files=changed,
  reused_cases=reuse,actual_new_strategy_processes=len(done)-len(reuse),source_studies=[str(h) for h in histories],cache_qualification_sha256=base.sha(qualification)))
 if status!='passed':raise RuntimeError('Recovery incomplete')
if __name__=='__main__':main()
