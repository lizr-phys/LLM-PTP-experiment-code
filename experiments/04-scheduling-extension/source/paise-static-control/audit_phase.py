"""Verify paired work and summarize the actual device timelines by phase."""
import argparse
import json
from pathlib import Path
from analyze import rows_at, save_csv


def run(root, dest):
    arms=("original","delayed_signal")
    pair=[]
    for a in arms:
        d=root/a
        run=json.loads((d/f"{a}.json").read_text())
        cfg=json.loads((d/"transition-config.json").read_text())
        raw=rows_at(d/f"{a}.csv")
        assert run["status"]=="passed"
        assert len(raw)==run["steps"]*run["layers"]*2==sum(run["checks"].values())
        assert run["device_ticks"]==sum(row["common_ticks"]+row["actual_ticks"] for row in raw)
        pair.append((run,cfg,raw))
    ref,new=pair
    for key in ("input_sha256","steps","seed","initialization","warmup_ticks","tick_hz","layers","layout_rows"):
        assert ref[0][key]==new[0][key]
    assert {k:v for k,v in ref[1].items() if k!="arm"}=={k:v for k,v in new[1].items() if k!="arm"}
    assert ref[1]["cold_prior_bias"]==0. and ref[1]["signal_delay_steps"]==1
    assert all(r["device"]=="gpu" for r in ref[2])
    start,end=ref[1]["hot_start_step_zero_based"],ref[1]["hot_end_excluded"]
    assert [(r["step"],r["layer"],r["operator"],r["gpu_ticks"]) for r in ref[2]]==[
            (r["step"],r["layer"],r["operator"],r["gpu_ticks"]) for r in new[2]]
    assert all(r["device"]==("pim" if r["operator"]=="AS" and start+1<=r["step"]<end+1 else "gpu")
        for r in new[2])
    assert ref[0]["checks"]=={"gpu":384} and new[0]["checks"]=={"gpu":288,"pim":96}
    unit=1e9/ref[0]["tick_hz"]
    rows=[]
    for label,a,b in (("cold_before",0,start),("contention",start,end),
                      ("cold_recovery",end,ref[0]["steps"]),
                      ("whole",0,ref[0]["steps"])):
        parts=[[r for r in arm[2] if a<=r["step"]<b] for arm in pair]
        time=[sum(r["common_ticks"]+r["actual_ticks"] for r in group)*unit for group in parts]
        rows.append(dict(phase=label,steps=b-a,baseline_ns=time[0],candidate_ns=time[1],
                          saved_ns=time[0]-time[1],speedup=time[0]/time[1],
                          candidate_pim_calls=sum(r["device"]=="pim" for r in parts[1])))
    save_csv(dest,rows)
    for row in rows:
        print(row)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    run(args.input,args.output)
