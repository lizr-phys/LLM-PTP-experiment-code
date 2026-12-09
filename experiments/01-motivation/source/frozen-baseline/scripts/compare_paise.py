#!/usr/bin/env python3
"""Compare real pretrained GPU-only/AS-only/AS+AV runs; no paper-performance claim."""
import argparse,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"scripts"))
from compare_m1 import compare,require

def clocks(directory):
    lines=(directory/"runner.log").read_text().splitlines()
    raw=Path([s.split("=",1)[1] for s in lines if s.startswith("RUN_DIRECTORY=")][-1])
    require(raw.resolve().is_relative_to(ROOT),"Raw log outside project")
    line=next(s for s in (raw/"stdout.log").read_text().splitlines() if s.startswith("PAISE_MEMORY "))
    values={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
    require(values["backend_cycles"]==values["gem5_cycles"]>0,"Backend/gem5 clock mismatch")
    return values

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu-only",required=True);p.add_argument("--as-only",required=True)
    p.add_argument("--as-av");p.add_argument("--output",required=True);a=p.parse_args()
    out=Path(a.output).resolve();require(out.is_relative_to(ROOT),"Output outside PAISE")
    runs={"gpu_only":Path(a.gpu_only).resolve(),"as_only":Path(a.as_only).resolve()}
    if a.as_av:runs["as_av"]=Path(a.as_av).resolve()
    try:
        gpu=json.loads((runs["gpu_only"]/"result.json").read_text())
        require(gpu["data_kind"]=="pretrained_gpt2_fp16","Pretrained checkpoint required")
        required_sha=gpu["weights_sha256"];pairs={};timing={};clock={}
        for variant,directory in runs.items():
            result=json.loads((directory/"result.json").read_text())
            require(result["weights_sha256"]==required_sha,"Checkpoint mismatch")
            if variant!="gpu_only":
                require(result["offload_policy"]==variant,"Wrong experiment arm")
                expected={"attention_scores"}|({"attention_values"} if variant=="as_av" else set())
                for layer in result["plan"]["plan"].values():
                    require({n for n,v in layer.items() if v=="pim"}==expected,"Unexpected FC/attention placement")
                pairs[variant]=compare({"gpu_only":runs["gpu_only"],"paise":directory})
                clock[variant]=clocks(directory)
            parts=result["timing"]["components"];hz=result["hardware"]["tick_hz"]
            initial=sum(x["duration_ticks"] for x in parts if x["phase"]=="initialization")
            timing[variant]=dict(decode_ms=result["timing"]["simulated_seconds"]*1000,
                initialization_ms=initial/hz*1000,
                decode_plus_initialization_ms=(result["timing"]["simulated_ticks"]+initial)/hz*1000)
        report=dict(functional_passed=True,complete_method_grid="as_av" in runs,
            paper_performance_reproduced=False,weights_sha256=required_sha,
            comparisons=pairs,clocks=clock,timing=timing,paths={k:str(v) for k,v in runs.items()},
            scope="Full pretrained GPT2 short decoding; explicit Fig15 arms on diagnostic hardware",
            unresolved=["GPU timing follows the declared simulation model; MI100 prediction error unknown",
                        "Host HIP software-stack overhead is outside current timing boundary",
                        "Paper sequence lengths/repetitions not yet executed",
                        "Paper PIM usable capacity and full DRAM timings unresolved"])
        hw=gpu["hardware"]
        report["paper_clock_mapping_matched"]=(hw["pim"]["mapping"]=="Scheme9" and
            hw["tick_hz"]//hw["pim"]["cycle_ticks"]==1200000000 and hw["gpu"]["clock_mhz"]==1200)
        if not report["paper_clock_mapping_matched"]:
            report["unresolved"].append("PIM clock/mapping differs from paper")
    except (ValueError,KeyError,OSError,StopIteration) as error:
        report=dict(functional_passed=False,paper_performance_reproduced=False,error=str(error))
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2));return 0 if report["functional_passed"] else 1
if __name__=="__main__":raise SystemExit(main())
