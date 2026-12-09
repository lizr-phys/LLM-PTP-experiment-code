#!/usr/bin/env python3
"""Package selected auditable results; large unique inputs stay on Ubuntu."""
import argparse,csv,datetime as dt,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
from paise.r2c2_grid import sha,dump

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');parser.add_argument('--primary',default='results/r2c2-closedloop-v3-20261029');parser.add_argument('--control',default='results/r2c2-stability-scale-v2-20261029');a=parser.parse_args()
 primary=Path(a.primary).resolve();control=Path(a.control).resolve();pilot=ROOT/'results/r2c2-stability-pilot-20261029'
 if not primary.is_relative_to(ROOT/'results') or not control.is_relative_to(ROOT/'results'):raise ValueError('Project results only')
 sub='preview' if a.partial else 'derived'
 if not a.partial:
  for study in (primary,control):
   if json.loads((study/'study.json').read_text())['status']!='passed' or json.loads((study/'derived/analysis.json').read_text())['status']!='passed':raise ValueError('Full studies not qualified')
 stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ');folder=ROOT/'handoff/r2c2-closedloop-20261029';folder.mkdir(parents=True,exist_ok=True)
 target=folder/('partial-' if a.partial else 'complete-');target=Path(str(target)+stamp+'.zip')
 if target.exists():raise ValueError('Never overwrite an export')
 files={};cache_files={}
 def add(path,name):
  path=Path(path)
  if path.is_file():
   if name in files and files[name]!=path:raise ValueError('Archive path collision')
   files[name]=path
 def cell(path,name):
  for part in ['result.json','execution.json','observations.csv','steps.csv','events.jsonl','theory-before-sampling.json',
    'shadow-feedback.csv','shadow-summary.json','shadow-theory-before-sampling.json','prefix-equivalence.json',
    'memory.csv','stdout.log','m5out/dla-cache-audit.json','m5out/config.ini','m5out/config.json','m5out/stats.txt']:
   add(path/part,name+'/'+part)
  audit=path/'m5out/dla-cache-audit.json';receipt=path/'execution.json'
  if audit.exists() and receipt.exists():
   directory=json.loads(receipt.read_text()).get('environment',{}).get('PAISE_DLA_PROFILE_CACHE')
   if directory:
    for key,h in json.loads(audit.read_text())['files'].items():cache_files[str(Path(directory)/(key+'.json'))]=h
 for key,study in [('primary',primary),('control',control),('pilot',pilot)]:
  for file in study.glob('*.json'):add(file,key+'/'+file.name)
  for file in study.glob('*.log'):add(file,key+'/'+file.name)
  selected_sub='derived' if key=='pilot' and (study/'derived/analysis.json').exists() else sub
  if (study/selected_sub).exists():
   for file in (study/selected_sub).glob('*'):add(file,key+'/'+selected_sub+'/'+file.name)
  for dirname in ['period-calibration-plans','period-forecasts']+[x.name for x in study.glob('analysis-receipts*') if x.is_dir()]:
   for file in (study/dirname).glob('*'):add(file,key+'/'+dirname+'/'+file.name)
  if key=='primary':
   summary=study/sub/'case-summary.csv'
   if summary.exists():
    with summary.open() as stream:names=[r['case'] for r in csv.DictReader(stream)]
    for name in names:cell(study/'cases'/name,key+'/cases/'+name)
  else:
   for path in (study/'cases').glob('*'):
    rec=path/'execution.json'
    if rec.exists() and json.loads(rec.read_text()).get('exit_code')==0:cell(path,key+'/cases/'+path.name)
 refs=json.loads((primary/'references.json').read_text());seen=set()
 for file in refs.values():
  path=Path(file).parent
  if str(path) not in seen:cell(path,'references/'+str(path.relative_to(ROOT/'results')));seen.add(str(path))
 history_roots=[primary]+[Path(x) for x in json.loads((primary/'plan.json').read_text()).get('source_studies',[])]
 history_roots.extend(ROOT/'results'/name for name in ['r2c2-closedloop-20261029','r2c2-closedloop-v2-20261029','r2c2-closedloop-v3-20261029'])
 for study in dict.fromkeys(history_roots):
  label=study.name
  for part in ['plan.json','provenance-before.json','study.json','interruption.json','host-watchdog-checkpoint.json','host-resource-amendment.json']:
   add(study/part,'lineage/'+label+'/'+part)
  for prefix in ['reference','reference-recovery','reference-attempts']:
   for path in (study/prefix).glob('*'):
    if ((path/'result.json').exists() or (path/'execution.json').exists()) and str(path) not in seen:
     cell(path,'references/'+str(path.relative_to(ROOT/'results')));seen.add(str(path))
  for file in study.glob('extra-core-queue*'):add(file,'lineage/'+label+'/'+file.name)
  for file in (study/'period-calibration-plans').glob('*.json'):add(file,'lineage/'+label+'/period-calibration-plans/'+file.name)
 qualification=ROOT/'results/r2c2-closedloop-cache-validation-20261029'
 add(qualification/'qualification.json','cache-validation/qualification.json')
 for name in ['cold','warm']:cell(qualification/name,'cache-validation/'+name)
 for file,h in cache_files.items():
  if sha(file)!=h:raise ValueError('Used profile changed')
  add(Path(file),'cache-profiles/'+Path(file).name)
 guards={}
 for study in [primary,control,pilot]:
  f=study/'provenance-before.json'
  if f.exists():guards.update(json.loads(f.read_text())['guard'])
 omitted=[]
 for name,h in guards.items():
  f=ROOT/name
  if f.is_file() and f.stat().st_size<5*1024**2 and f.suffix not in ('.opt','.npz','.bin'):
   add(f,'source/'+name)
  else:omitted.append(dict(path=str(f),sha256=h,bytes=f.stat().st_size if f.exists() else None))
 for prefix in ['scripts','configs/gem5','tests']:
  for file in (ROOT/prefix).glob('*r2c2*.py'):add(file,'source/'+str(file.relative_to(ROOT)))
 for name in ['scripts/dla_profile_cache.py','scripts/export_r2c2_closedloop.py','scripts/finalize_r2c2_closedloop.py']:
  add(ROOT/name,'source/'+name)
 for file in (ROOT/'docs').glob('r2c2-closedloop*.md'):add(file,'docs/'+file.name)
 add(ROOT/'results/r2c2-closedloop-20261029/inputs/inputs.json','inputs/inputs.json')
 metadata=dict(status='partial' if a.partial else 'complete',created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
  primary_source=str(primary),control_source=str(control),source_scope='One pretrained GPT2 layer0 attention fragment; architectural GPU timing; actual PIM simulation',
  unique_npz_inputs_and_weights_remain_on_ubuntu=True,windows_copy_not_authoritative_source=True,
  omitted_large_or_compiled_dependencies=omitted,live_metadata_is_explicit_snapshot=True,
  archive_paths_are_copies_of_real_files=True,selected_files=len(files),primary_analysis=json.loads((primary/sub/'analysis.json').read_text()))
 entries=[]
 with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
  for name,path in sorted(files.items()):
   payload=path.read_bytes();digest=hashlib.sha256(payload).hexdigest();archive.writestr(name,payload)
   entries.append(dict(path=name,bytes=len(payload),sha256=digest,ubuntu_source=str(path),snapshot_at=dt.datetime.now(dt.timezone.utc).isoformat()))
  archive.writestr('manifest.json',json.dumps(dict(**metadata,files=entries),ensure_ascii=False,indent=2)+'\n')
 receipt=dict(status='passed',archive=str(target),bytes=target.stat().st_size,sha256=sha(target),selected_files=len(files),partial=a.partial)
 dump(folder/('latest-partial.json' if a.partial else 'latest-complete.json'),receipt)
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
