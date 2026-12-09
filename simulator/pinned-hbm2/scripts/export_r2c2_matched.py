#!/usr/bin/env python3
"""Export a small, checksummed research handoff; keep weights/builds on Ubuntu."""
import argparse,json,zipfile
from pathlib import Path
from run_r2c2_matched import ROOT,sha,dump
def main():
 p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
 a=p.parse_args();out=a.study.resolve();archive=a.archive.resolve()
 if not out.is_relative_to(ROOT/'results') or not archive.is_relative_to(out) or archive.exists():raise ValueError('new study archive only')
 check=json.loads((out/'analysis/validation.json').read_text())
 ex=json.loads((out/'analysis-execution.json').read_text())
 if check['status']!='passed' or ex['exit_code']!=0:raise ValueError('complete verified analysis required')
 files={}
 def add(rel,source):
  path=source.resolve()
  if not path.is_relative_to(ROOT) or not path.is_file() or path.stat().st_size>50*1024**2:raise ValueError('delivery scope '+str(path))
  if rel in files:raise ValueError('duplicate destination '+rel)
  files[rel]=path
 for f in sorted(out.iterdir()):
  if f.is_file() and f.suffix in ['.json','.log'] and f.name!='delivery-manifest.json':add(f.name,f)
 for f in sorted((out/'analysis').iterdir()):
  if f.is_file():add('analysis/'+f.name,f)
 for cell in sorted((out/'cases').iterdir()):
  if not (cell/'result.json').is_file():raise ValueError('unfinished case '+cell.name)
  e=json.loads((cell/'execution.json').read_text())
  if e['exit_code']!=0:raise ValueError('failed case')
  names=set(e['output_sha256'])|{'execution.json','stdout.log','memory.csv','progress.json','m5out/config.ini','m5out/config.json'}
  for n in sorted(names):
   f=cell/n
   if f.is_file():add('cases/'+cell.name+'/'+n,f)
 before=json.loads((out/'provenance-before.json').read_text())
 for k,v in before['references'].items():
  path=Path(v['path'])
  if sha(path)!=v['sha256']:raise ValueError('reference changed')
  for n in ['result.json','execution.json','observations.csv','steps.csv','events.jsonl','m5out/dla-cache-audit.json']:
   f=path.parent/n
   if f.is_file():add('references/'+k+'/'+n,f)
 runtime=set(json.loads((out/'runtime.json').read_text()))
 for n in ['resident-extension-runtime.json','zero-control-runtime.json']:
  f=out/n
  if f.is_file():runtime.update(json.loads(f.read_text()))
 runtime.update(['scripts/run_r2c2_resident_control.py','scripts/analyze_r2c2_matched.py','scripts/finalize_r2c2_matched.py',
  'scripts/export_r2c2_matched.py','scripts/dla_profile_cache.py','src/paise/hardware.py','src/paise/layout.py',
  'src/paise/statistics.py','src/paise/backend.py','configs/hardware/gpu_trace_512.json'])
 for n in sorted(runtime):add('source/'+n,ROOT/n)
 add('README.md',ROOT/'docs/r2c2-matched-20261104.md')
 manifest=dict(status='verified_selected_delivery',verified_actual_runs=check['verified_actual_runs'],
  complete_normal_workloads=check['complete_normal_workloads'],source_authority=str(ROOT),
  files=[dict(path=n,bytes=f.stat().st_size,sha256=sha(f)) for n,f in sorted(files.items())],
  excluded=['model weights','large input fixtures','gem5 binary','redundant progress previews'])
 mp=out/'delivery-manifest.json';dump(mp,manifest)
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for n,f in sorted(files.items()):z.write(f,n)
  z.write(mp,mp.name)
 print(json.dumps(dict(archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
  files=len(files),logical_bytes=sum(x['bytes'] for x in manifest['files']),manifest_sha256=sha(mp)),indent=2))
if __name__=='__main__':main()
