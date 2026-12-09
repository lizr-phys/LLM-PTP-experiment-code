#!/usr/bin/env python3
"""Post hoc filter explanation; prior forecasts remain unchanged and independently registered."""
import csv,datetime as dt,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
from paise.r2c2_grid import sha,dump,write_csv

def read(path):
 with Path(path).open() as f:return list(csv.DictReader(f))
def period(a):return next((p for p in range(1,len(a)//3+1) if a[p:]==a[:-p]),None)
def main():
 study=ROOT/'results/r2c2-stability-scale-v3-20261030';out=study/'derived';out.mkdir(exist_ok=True)
 compared=read(study/'preview/stability-theory-comparison.csv');evidence=[];deviations=[];bounds=[]
 for context in [128,512,1024]:
  case=study/'cases'/f'b4-c{context}';receipt=json.loads((case/'execution.json').read_text())
  if receipt.get('exit_code')!=0:raise ValueError('Incomplete B4 control')
  raw=read(case/'observations.csv');forecast_path=study/'period-forecasts'/f'b4-c{context}.json';forecast=json.loads(forecast_path.read_text())
  if dt.datetime.fromisoformat(forecast['registered_at'])>=dt.datetime.fromisoformat(receipt['started_at']):raise ValueError('Late forecast')
  reference=Path(forecast['reference']);cal=json.loads(reference.read_text());source=read(reference.parent/'observations.csv')
  for operator in ['AS','AV']:
   actual=[int(r['actual_ticks']) for r in raw if r['operator']==operator]
   old=[int(r['actual_ticks']) for r in source if r['operator']==operator]
   p=period(old);target_p=period(actual)
   if p is None or p!=target_p:raise ValueError('Observed period differs from independent calibration')
   mu=cal['means_ticks'][operator];cycle=math.fsum(old[:p])/p
   phase_window_errors=[math.fsum(old[(phase-i)%p] for i in range(8))/8/mu-1 for phase in range(p)]
   subset=[r for r in compared if int(r['batch'])==4 and int(r['context'])==context and r['operator']==operator]
   if len(subset)!=21 or any(r['period_confirmation_matches']!='True' for r in subset):raise ValueError('Independent periodic confirmation mismatch')
   evidence.append(dict(batch=4,context=context,operator=operator,calibration_samples=cal['samples'],calibration_period=p,actual_period=target_p,
    window=8,whole_periods_in_window=8%p==0,reference_mean_ticks=mu,cycle_mean_ticks=cycle,dc_relative_offset=cycle/mu-1,
    maximum_window_relative_error=max(map(abs,phase_window_errors)),ideal_confirmation_mismatches=sum(int(r['update_difference'])!=0 for r in subset),
    periodic_confirmation_mismatches=0,forecast_registered_before_target=True,forecast_sha256=sha(forecast_path),
    actual_observations_sha256=sha(case/'observations.csv'),calibration_observations_sha256=sha(reference.parent/'observations.csv')))
   vmax=max(map(abs,phase_window_errors))
   actual_vmax=max(abs(math.fsum(actual[j-7:j+1])/8/mu-1) for j in range(7,len(actual)))
   bound_applicable=vmax<.01 and actual_vmax<=vmax+1e-12
   for r in subset:
    lam=float(r['lambda_value']);actual_k=int(r['actual_confirmed_update'])
    bound=None if not bound_applicable else max(1,math.ceil(math.log((.01-vmax)/(.99-vmax))/math.log(lam)-1e-12))+7
    bounds.append(dict(batch=4,context=context,operator=operator,lambda_value=lam,calibration_window_error_bound=vmax,
     actual_window_error_max=actual_vmax,bound_applicable=bound_applicable,ideal_confirmed_update=int(r['ideal_confirmed_update']),
     periodic_predicted_confirmed_update=int(r['period_predicted_confirmed_update']),actual_confirmed_update=actual_k,
     guaranteed_confirmation_update_upper_bound=bound,upper_bound_violated=None if bound is None else actual_k>bound))
    if int(r['update_difference']):
     deviations.append({k:r[k] for k in ['batch','context','operator','lambda_value','ideal_confirmed_update','actual_confirmed_update','period_predicted_confirmed_update','update_difference']})
 write_csv(out/'period-filter-convergence-bounds.csv',bounds)
 write_csv(out/'period-filter-mechanism.csv',evidence);write_csv(out/'period-filter-confirmation-deviations.csv',deviations)
 dump(out/'period-filter-mechanism.json',dict(generated_at=dt.datetime.now(dt.timezone.utc).isoformat(),analysis_source_sha256=sha(Path(__file__)),
  status='passed_for_completed_B4_subset',physical_processes=3,paired_operator_states=126,post_hoc_mechanism_explanation=True,prior_forecast_refitted=False,
  noise_response='Moving average sin(r*w/2)/(r*sin(w/2)); EMA (1-lambda)/sqrt(1+lambda^2-2*lambda*cos(w))',
  evidence=evidence,deviations=deviations,bound_endpoints=len(bounds),upper_bound_violations=sum(r["upper_bound_violated"] is True for r in bounds),bound_undefined=sum(not r["bound_applicable"] for r in bounds)))
 print(json.dumps(dict(evidence=evidence,deviations=deviations),indent=2))
if __name__=='__main__':main()
