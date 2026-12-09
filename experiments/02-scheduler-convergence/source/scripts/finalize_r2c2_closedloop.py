#!/usr/bin/env python3
"""Finish analysis and audited export for one ongoing collection; no recurring task."""
import argparse,csv,datetime as dt,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
from paise.r2c2_grid import sha,dump

def read_json(p):
 for _ in range(20):
  try:return json.loads(Path(p).read_text())
  except (OSError,json.JSONDecodeError):time.sleep(.1)
 return {}
def stamp():return dt.datetime.now(dt.timezone.utc).isoformat()
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--primary',required=True);parser.add_argument('--control',required=True);parser.add_argument('--receipts',default='analysis-receipts');a=parser.parse_args()
 primary=Path(a.primary).resolve();control=Path(a.control).resolve();pilot=ROOT/'results/r2c2-stability-pilot-20261029'
 if not primary.is_relative_to(ROOT/'results') or not control.is_relative_to(ROOT/'results'):raise ValueError('Project results only')
 folder=primary/a.receipts
 if folder.parent!=primary or not a.receipts.startswith('analysis-receipts'):raise ValueError('Invalid receipt folder')
 folder.mkdir(exist_ok=False)
 source_names=['scripts/analyze_r2c2_closedloop.py','scripts/analyze_r2c2_stability_control.py','scripts/export_r2c2_closedloop.py','scripts/finalize_r2c2_closedloop.py']
 frozen={n:sha(ROOT/n) for n in source_names};dump(folder/'plan.json',dict(at=stamp(),sources=frozen,primary=str(primary),control=str(control),expected_cases=126,expected_control_processes=12,
  programmatic_qa_only=True,final_all_shape_visual_review_required=True))
 env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'};python='/home/lizr/software/venvs/research-base/bin/python';sequence=0
 def verify_sources():
  if any(sha(ROOT/n)!=h for n,h in frozen.items()):raise ValueError('Analysis/export source changed after registration')
 def run(label,argv,strict=True):
  nonlocal sequence
  verify_sources();sequence+=1;prefix=folder/f'{sequence:03d}-{label}';before={n:sha(ROOT/n) for n in source_names};started=stamp()
  with prefix.with_suffix('.log').open('wb') as f:r=subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
  after={n:sha(ROOT/n) for n in source_names}
  receipt=dict(label=label,argv=argv,cwd=str(ROOT),started_at=started,ended_at=stamp(),exit_code=r.returncode,source_before=before,source_after=after,log_sha256=sha(prefix.with_suffix('.log')))
  outputs={}
  for study in [primary,control,pilot]:
   for name in ['analysis.json','figure-exports.json','layout-qa.json']:
    f=study/'derived'/name
    if f.exists():outputs[str(f)]=sha(f)
  receipt['derived_output_sha256']=outputs
  dump(prefix.with_suffix('.json'),receipt)
  if before!=after or (strict and r.returncode!=0):raise ValueError('Stage failed: '+label)
  return r.returncode==0
 def figures(study,sub,expected):
  path=study/sub;exports=read_json(path/'figure-exports.json');layout=read_json(path/'layout-qa.json')
  if len(exports)!=expected*3 or len(layout)!=expected:raise ValueError('Figure coverage')
  from PIL import Image
  for e in exports:
   f=path/e['path']
   if sha(f)!=e['sha256']:raise ValueError('Figure changed')
   if f.suffix=='.png':
    with Image.open(f) as im:
     if any(abs(v-300)>1 for v in im.info.get('dpi',(0,0))):raise ValueError('PNG DPI')
   if f.suffix=='.svg' and '<text' not in f.read_text():raise ValueError('SVG text is not editable')
   if f.suffix=='.pdf':
    data=f.read_bytes()
    if not data.startswith(b'%PDF') or b'%%EOF' not in data[-1024:]:raise ValueError('PDF structure')
  if any(row['text_outside_canvas'] for row in layout):raise ValueError('Figure label outside canvas')
  return dict(status='passed',figures=expected,exports=expected*3,png_dpi=300,svg_text_editable=True,text_inside_canvas=True,
   pdf_structure_checked=True,final_full_visual_review='pending',windows_embedded_font_check='performed after transfer')
 try:
  dump(primary/'finalization-status.json',dict(status='running',phase='pilot_analysis',at=stamp()))
  if not run('pilot-analysis',[python,'scripts/analyze_r2c2_stability_control.py','--output',str(pilot)]):raise ValueError('Pilot analysis failed')
  pilotqa=figures(pilot,'derived',4);dump(folder/'pilot-figure-qa.json',pilotqa)
  last=(-1,-1);last_snapshot=0;primary_done=False;control_done=False
  while not (primary_done and control_done):
   verify_sources();ps=read_json(primary/'study.json');cs=read_json(control/'study.json')
   if ps.get('status')=='incomplete' or cs.get('status')=='incomplete':raise ValueError('Collection incomplete; preserve all evidence')
   count=(ps.get('completed',0),cs.get('completed',0))
   if ps.get('status')=='passed' and not primary_done:
    run('primary-final-analysis',[python,'scripts/analyze_r2c2_closedloop.py','--output',str(primary)])
    report=read_json(primary/'derived/analysis.json')
    if (report['completed_cases'],report['operator_endpoints'],report['paired_performance_rows'])!=(126,252,84):raise ValueError('Primary analysis coverage')
    if report['pim_bitwise_checks']+report['gpu_numerical_checks']!=15840:raise ValueError('Primary numerical coverage')
    with (primary/'derived/per-step-theory.csv').open() as f:
     if sum(1 for _ in csv.DictReader(f))!=6912:raise ValueError('Per-step theory coverage')
    dump(folder/'primary-figure-qa.json',figures(primary,'derived',6));primary_done=True
   if cs.get('status')=='passed' and not control_done:
    run('control-final-analysis',[python,'scripts/analyze_r2c2_stability_control.py','--output',str(control)])
    report=read_json(control/'derived/analysis.json')
    if (report['actual_processes'],report['operator_endpoints'],report['pim_bitwise_checks_including_warmup'])!=(12,504,2112):raise ValueError('Control coverage')
    with (control/'derived/process-audit.csv').open() as f:
     if sum(int(r['shadow_rows']) for r in csv.DictReader(f))!=40320:raise ValueError('Online state coverage')
    dump(folder/'control-figure-qa.json',figures(control,'derived',4));control_done=True
   if count!=last and time.monotonic()-last_snapshot>180 and not (primary_done and control_done):
    if not primary_done:run('primary-partial-analysis',[python,'scripts/analyze_r2c2_closedloop.py','--output',str(primary),'--partial'],strict=False)
    if count[1]>0 and not control_done:run('control-partial-analysis',[python,'scripts/analyze_r2c2_stability_control.py','--output',str(control),'--partial'],strict=False)
    last=count;last_snapshot=time.monotonic()
   dump(primary/'finalization-status.json',dict(status='running',phase='waiting_for_remaining_collection',primary_cases=count[0],control_processes=count[1],primary_analysis_complete=primary_done,control_analysis_complete=control_done,at=stamp()))
   if not (primary_done and control_done):time.sleep(20)
  dump(primary/'finalization-status.json',dict(status='analysis_passed',phase='exporting_validated_data',at=stamp(),primary_cases=126,control_processes=12,full_visual_review='pending'))
  run('complete-export',[python,'scripts/export_r2c2_closedloop.py','--primary',str(primary),'--control',str(control)])
  export=read_json(ROOT/'handoff/r2c2-closedloop-20261029/latest-complete.json')
  dump(primary/'finalization-status.json',dict(status='passed',phase='data_analysis_and_export_complete',at=stamp(),export=export,
   actual_cases=126,actual_control_processes=12,control_paired_conditions=252,visual_review='full_final_grid_still_requires_visual_inspection',original_Fig7_reproduced=False))
 except Exception as ex:
  dump(primary/'finalization-status.json',dict(status='needs_attention',at=stamp(),error=str(ex),traceback=traceback.format_exc(),raw_data_preserved=True))
  raise
if __name__=='__main__':main()
