#!/usr/bin/env python3
"""Wait for frozen queues, then analyse; final visual QA remains explicit."""
from pathlib import Path
import json,os,subprocess,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/r2c2-matched-20261104'
def main():
 while True:
  statuses={}
  for stage in ['smoke','remaining','resident-extension','zero-control']:
   p=OUT/('collector-'+stage+'.json')
   statuses[stage]=json.loads(p.read_text())['status'] if p.exists() else 'pending'
  if 'failed' in statuses.values():raise RuntimeError('a registered collector failed: '+str(statuses))
  if all(x=='passed' for x in statuses.values()):break
  time.sleep(5)
 cmd=['/home/lizr/software/venvs/research-base/bin/python','-B','scripts/analyze_r2c2_matched.py','--study',str(OUT)]
 p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
 (OUT/'final-analysis.log').write_text(p.stdout+p.stderr)
 (OUT/'analysis-execution.json').write_text(json.dumps(dict(argv=cmd,cwd=str(ROOT),exit_code=p.returncode,
  status='analysed_awaiting_visual_QA' if p.returncode==0 else 'analysis_failed'),indent=2)+'\n')
 print(p.stdout+p.stderr,flush=True)
 raise SystemExit(p.returncode)
if __name__=='__main__':main()
