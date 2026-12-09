#!/usr/bin/env python3
"""Register independent periodic forecasts before supplementary sampling."""
import argparse,csv,json,math,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
from paise.r2c2_grid import sha,dump

def read(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def period(a):
 return next((p for p in range(1,len(a)//3+1) if a[p:]==a[:-p]),None)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--primary',required=True);parser.add_argument('--output',required=True);a=parser.parse_args()
 primary=Path(a.primary).resolve();out=Path(a.output).resolve()
 if not primary.is_relative_to(ROOT/'results') or not out.is_relative_to(ROOT/'results'):raise ValueError('Project results only')
 while not (out/'plan.json').exists():time.sleep(5)
 own=sha(Path(__file__));folder=out/'period-forecasts';folder.mkdir(exist_ok=True)
 dump(folder/'plan.json',dict(source_sha256=own,registered_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
  source='Only independently qualified primary calibration; no primary strategy or supplementary observations used to fit',
  assumption='Exact calibration period and initial post-warmup phase persist in a fresh fixed-PIM process',
  targets=12,window=8,hold=8,epsilon=.01,bias=-.99,samples=80))
 done=[]
 while len(done)<12:
  try:refs=json.loads((primary/'references.json').read_text())
  except (OSError,json.JSONDecodeError):time.sleep(5);continue
  state=json.loads((primary/'study.json').read_text())
  for b in (4,8,16,32):
   for c in (128,512,1024):
    key=f'b{b}-c{c}-p1024';name=f'b{b}-c{c}'
    if name in done or key not in refs:continue
    if (out/'cases'/name/'execution.json').exists():raise ValueError('Target already started; cannot back-register forecast')
    reference=Path(refs[key]);cal=json.loads(reference.read_text());receipt=json.loads((reference.parent/'execution.json').read_text())
    if cal['status']!='passed' or receipt.get('exit_code')!=0 or sha(reference)!=receipt['result_sha256']:raise ValueError('Reference not qualified')
    obs=reference.parent/'observations.csv';steps=reference.parent/'steps.csv'
    if sha(obs)!=receipt['observations_csv_sha256'] or sha(steps)!=receipt['steps_csv_sha256']:raise ValueError('Reference changed')
    data=read(obs);stepvals=[int(x['total_ticks']) for x in read(steps)];sp=period(stepvals);rows=[];trajectories=[];cycles={}
    for op in ('AS','AV'):
     vals=[int(x['actual_ticks']) for x in data if x['operator']==op];p=period(vals)
     cycles[op]=dict(period=p,cycle_ticks=None if p is None else vals[:p])
     if p is None:continue
     actual=[vals[i%p] for i in range(80)];mu=cal['means_ticks'][op];ratios=[v/(mu*.01) for v in actual]
     for hundred in range(70,91):
      lam=hundred/100;means=[];streak=0;confirmed=None;errors=[]
      for i in range(80):
       if i>=7:
        means.append(math.fsum(ratios[i-7:i+1])/8);n=len(means)
        eta=lam**n+(1-lam)*math.fsum(lam**(n-1-j)*v for j,v in enumerate(means))
        err=eta*.01-1;streak=streak+1 if abs(err)<=.01+1e-12 else 0
        if streak>=8 and confirmed is None:confirmed=n
       else:eta=1.;err=-.99;n=0
       errors.append(err);trajectories.append(dict(operator=op,lambda_value=lam,observation=i+1,update=n,eta_after=eta,error_signed=err))
      ob=None if confirmed is None else confirmed+7
      elapsed=None if ob is None or sp is None else sum(stepvals[i%sp] for i in range(ob))
      rows.append(dict(operator=op,lambda_value=lam,period=p,predicted_confirmed_update=confirmed,predicted_confirmed_observation=ob,
       predicted_censored=confirmed is None,predicted_elapsed_ticks=elapsed,predicted_sustained_to_end=False if ob is None else all(abs(x)<=.01+1e-12 for x in errors[ob-8:])))
    dump(folder/(name+'.json'),dict(registered_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
     predictor_source_sha256=own,predictor_source_path=str(Path(__file__).relative_to(ROOT)),batch=b,context=c,reference=str(reference),reference_sha256=sha(reference),
     calibration_observations_sha256=sha(obs),calibration_steps_sha256=sha(steps),cycles=cycles,step_period=sp,
     assumed_same_post_warmup_phase=True,target_started_at_registration=False,source_target_data_used_to_fit=False,
     predictions=rows,trajectories=trajectories))
    done.append(name);print('PERIOD_FORECAST_READY',name,len(rows),flush=True)
  dump(folder/'status.json',dict(status='passed' if len(done)==12 else 'running',completed=done,source_unchanged=sha(Path(__file__))==own))
  if state['status']=='incomplete':raise RuntimeError('Primary incomplete')
  if len(done)<12:time.sleep(10)
if __name__=='__main__':main()
