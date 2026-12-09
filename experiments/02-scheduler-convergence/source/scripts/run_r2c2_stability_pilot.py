#!/usr/bin/env python3
"""One extra physical pilot to validate observer and analysis before12 controls."""
import ast,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_r2c2_closedloop as base

def main():
 primary=ROOT/'results/r2c2-closedloop-v3-20261029';formal=ROOT/'results/r2c2-stability-scale-v2-20261029'
 out=ROOT/'results/r2c2-stability-pilot-20261029'
 if out.exists():raise ValueError('Never overwrite pilot')
 out.mkdir();inputs=ROOT/'results/r2c2-closedloop-20261029/inputs'
 plan=json.loads((formal/'plan.json').read_text());plan['cases']=[x for x in plan['cases'] if x['name']=='b4-c128'];plan.update(
  registered_at=base.stamp(),physical_processes=1,paired_parameter_conditions=21,operator_endpoints=42,
  pilot=True,primary_must_pass_before_sampling=False,qualified_matching_fixed_prefix_required=True,
  purpose='Additional physical instrument/analysis validation; not counted among12 formal controls')
 guard=json.loads((formal/'provenance-before.json').read_text())['guard'];guard['scripts/run_r2c2_stability_pilot.py']=base.sha(Path(__file__))
 for n,h in guard.items():
  if base.sha(ROOT/n)!=h:raise ValueError('Changed runtime')
 base.dump(out/'plan.json',plan);base.dump(out/'provenance-before.json',dict(at=base.stamp(),guard=guard,inputs=json.loads((inputs/'inputs.json').read_text())))
 base.dump(out/'study.json',dict(status='waiting_for_free_slot',planned=1,completed=0))
 (out/'theory-preregistered.csv').write_bytes((formal/'theory-preregistered.csv').read_bytes())
 while True:
  q=primary/'ready-b4-queue-v2.json'
  if q.exists() and json.loads(q.read_text())['status']=='passed':break
  time.sleep(10)
 prior=primary/'cases/scale-b4-c128-s7-l80-e-99-fixed';pr=json.loads((prior/'result.json').read_text());pe=json.loads((prior/'execution.json').read_text())
 if pr['status']!='passed' or pe.get('exit_code')!=0 or base.sha(prior/'result.json')!=pe['result_sha256']:raise ValueError('Prefix not qualified')
 (out/'period-forecasts').mkdir();(out/'period-forecasts/b4-c128.json').write_bytes((formal/'period-forecasts/b4-c128.json').read_bytes())
 refs=json.loads((primary/'references.json').read_text());ref=Path(refs['b4-c128-p1024'])
 node=next(n for n in ast.walk(ast.parse((ROOT/'scripts/run_r2c2_closedloop.py').read_text())) if isinstance(n,ast.FunctionDef) and n.name=='execute')
 source=ast.unparse(node).replace('configs/gem5/r2c2_closedloop.py','configs/gem5/r2c2_stability_control.py').replace('2400','7200')
 ns=dict(vars(base),out=out,inputs=inputs);exec(compile(source,'<pilot-control-execute>','exec'),ns)
 cache=ROOT/'results/r2c2-closedloop-cache-validation-20261029/profiles';os.environ['PAISE_DLA_PROFILE_CACHE']=str(cache)
 c=plan['cases'][0];result=ns['execute']('cases/'+c['name'],c,ref);cell=out/'cases'/c['name'];rec=json.loads((cell/'execution.json').read_text())
 if result['status']!='passed' or rec.get('exit_code')!=0:raise ValueError('Pilot failed')
 for name in ['shadow-feedback.csv','shadow-summary.json','shadow-theory-before-sampling.json']:
  rec[name.replace('.','_')+'_sha256']=base.sha(cell/name)
 rec.update(dla_cache_audit_sha256=base.sha(cell/'m5out/dla-cache-audit.json'),environment=dict(PAISE_DLA_PROFILE_CACHE=str(cache)),host_timeout_seconds=7200)
 base.dump(cell/'execution.json',rec)
 checks={}
 for name in ['observations.csv','steps.csv','events.jsonl']:
  target=(prior/name).read_text().splitlines();actual=(cell/name).read_text().splitlines();checks[name]=target==actual[:len(target)]
 base.dump(cell/'prefix-equivalence.json',dict(status='passed' if all(checks.values()) else 'failed',source=str(prior),checks=checks))
 changed=[n for n,h in guard.items() if base.sha(ROOT/n)!=h]
 status='passed' if all(checks.values()) and not changed else 'incomplete'
 base.dump(out/'study.json',dict(status=status,planned=1,completed=1,changed_runtime_files=changed,pilot=True))
 if status!='passed':raise ValueError('Pilot prefix/runtime failed')
if __name__=='__main__':main()
