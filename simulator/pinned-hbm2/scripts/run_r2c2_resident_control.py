#!/usr/bin/env python3
"""Register/run the same resident control in a fresh matched study."""
import argparse,json,math,concurrent.futures as cf
from pathlib import Path
from types import SimpleNamespace
from run_r2c2_matched import ROOT,sha,dump,stamp,execute as normal_execute
from run_r2c2_matched_resident import execute
import sys
sys.path.insert(0,str(ROOT/'src'))
from paise.hardware import Hardware
from paise.layout import Layout,ColumnSequentialLayout
from paise.scheduler import StaticScheduler

def prepare(out):
 if not out.is_relative_to(ROOT/'results') or not (out/'plan.json').exists():raise ValueError('registered matched study required')
 if (out/'resident-extension-plan.json').exists():raise ValueError('already registered')
 plan=json.loads((out/'plan.json').read_text());before=json.loads((out/'provenance-before.json').read_text())
 hw=Hardware(ROOT/'configs/hardware/gpu_trace_512.json');proxy=SimpleNamespace(pim=hw.pim,pack_cost=lambda *a:SimpleNamespace(upper_ticks=0));items=[]
 for c in [x for x in plan['cases'] if x['policy']=='paper']:
  ref=before['references'][f"b{c['batch']}-c{c['context']}-p1024"];b=c['batch'];context=c['context'];decisions=[]
  scheduler=StaticScheduler(SimpleNamespace(layers=12,heads=12,max_sequence=context+c['samples']),proxy,context,b)
  for op,name in [('AS','attention_scores'),('AV','attention_values')]:
   layout=Layout(b*12,1024,64,hw.pim['channels'],4) if op=='AS' else ColumnSequentialLayout(b*12,64,1024,hw.pim['channels'],1)
   gpu=hw.cost(b*12*(context*64+(64 if op=='AS' else context))*2,b*12*(context if op=='AS' else 64)*2,3*b*12*context*64,math.ceil(b*12*(context if op=='AS' else 64)/4)).upper_ticks
   full=(1+c['bias'])*ref['means_ticks'][op]
   decisions.append(scheduler.decide(name,layout,gpu,full,0,0,0))
  items.append(dict(case=c['name'],resident_allocation=scheduler.allocate(decisions)))
 dump(out/'resident-baseline-plans-before-controls.json',dict(registered_at_UTC=stamp(),registered_before_control_outcomes=True,cases=items))
 c=dict(name='b8-c1024-s7-d20-paper-resident-e2000-r32',stage='negative-control',policy='paper',batch=8,context=1024,capacity=1024,bias=.2,epsilon=.2,samples=32,seed=7,priority=0)
 dump(out/'resident-extension-plan.json',dict(registered_at=stamp(),cases=[c],reason='shared initialization is sunk in placement score and retained in actual total'))
 runtime=json.loads((out/'runtime.json').read_text())
 for n in ['src/paise/r2c2_matched_resident.py','configs/gem5/r2c2_matched_resident.py','scripts/run_r2c2_matched_resident.py','scripts/run_r2c2_resident_control.py']:runtime[n]=sha(ROOT/n)
 dump(out/'resident-extension-runtime.json',runtime)
 zero=[dict(name='b8-c1024-s7-d0-'+policy+'-e2000-r32',stage='zero-control',policy='paper' if policy=='paper-resident' else policy,
  batch=8,context=1024,capacity=1024,bias=0.,epsilon=.2,samples=32,seed=7,priority=0) for policy in ['paper-resident','probe_freeze']]
 dump(out/'zero-control-plan.json',dict(registered_at=stamp(),cases=zero,reason='no-error control'))
 dump(out/'zero-control-runtime.json',runtime)
 print('REGISTERED_RESIDENT_AND_ZERO_CONTROLS',out)
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['prepare','run'],required=True)
 a=p.parse_args();out=a.output.resolve()
 if a.stage=='prepare':prepare(out);return
 for stage in ['smoke','remaining']:
  if json.loads((out/('collector-'+stage+'.json')).read_text())['status']!='passed':raise ValueError('complete main queue first')
 runtime=json.loads((out/'resident-extension-runtime.json').read_text())
 for n,h in runtime.items():
  if sha(ROOT/n)!=h:raise ValueError('runtime changed '+n)
 before=json.loads((out/'provenance-before.json').read_text())
 c=json.loads((out/'resident-extension-plan.json').read_text())['cases'][0]
 done=execute(out,c,runtime,before)
 dump(out/'collector-resident-extension.json',dict(status='passed',completed=1,done=[done],at=stamp()))
 zero=json.loads((out/'zero-control-plan.json').read_text())['cases']
 with cf.ThreadPoolExecutor(max_workers=2) as pool:
  jobs=[pool.submit(execute if c['policy']=='paper' else normal_execute,out,c,runtime,before) for c in zero]
  zero_done=[j.result() for j in jobs]
 dump(out/'collector-zero-control.json',dict(status='passed',completed=2,done=zero_done,at=stamp()))
if __name__=='__main__':main()
