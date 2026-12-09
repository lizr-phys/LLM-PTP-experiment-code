#!/usr/bin/env python3
"""Offline audit of one frozen static attention plan against measured costs."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.motivation import read_json,dump_json,write_csv,m2_audit,sha
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True);p.add_argument("--profile",required=True)
    p.add_argument("--hardware",required=True);p.add_argument("--epsilon",type=float,default=.05)
    p.add_argument("--output-dir",required=True)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    paths=[(ROOT/value).resolve() for value in (a.run,a.profile,a.hardware,a.output_dir)]
    if any(not path.is_relative_to(ROOT) for path in paths):p.error("Stay inside PAISE")
    if not 0<=a.epsilon<1:p.error("epsilon must be in [0,1)")
    run,profile_path,hardware,out=paths
    out.mkdir(parents=True,exist_ok=False)
    summary,rows,plans=m2_audit(run,read_json(profile_path),hardware,a.epsilon)
    summary["profile_sha256"]=sha(profile_path)
    write_csv(out/"executions.csv",rows);write_csv(out/"plan-entries.csv",plans)
    token_rows=[]
    for token in sorted({row["token"] for row in rows}):
        selected=[row for row in rows if row["token"]==token]
        token_rows.append(dict(token=token,context_length=selected[0]["context_length"],
            eligible=len(selected),wrong=sum(row["wrong"] for row in selected),
            wrong_rate=sum(row["wrong"] for row in selected)/len(selected),
            gpu_should_be_pim=sum(row["direction"]=="gpu_should_be_pim" for row in selected),
            pim_should_be_gpu=sum(row["direction"]=="pim_should_be_gpu" for row in selected),
            local_regret_ticks=sum(row["regret_ticks"] for row in selected)))
    write_csv(out/"tokens.csv",token_rows);dump_json(out/"summary.json",summary)
    print("M2_ANALYSIS",out,"wrong_rate",summary["material_wrong_rate"])
if __name__=="__main__":main()
