#!/usr/bin/env python3
"""Check exclusive idle acceleration against the unchanged per-cycle path."""
import argparse,hashlib,json,re,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",required=True);a=p.parse_args()
    out=(ROOT/a.output_dir).resolve()
    if sys.platform!="linux" or not out.is_relative_to(ROOT):p.error("Run inside the Ubuntu project")
    out.mkdir(parents=True,exist_ok=False)
    state=dict(status="running",runs={},scope="same transactions and timing, with/without exclusive idle batching")
    def save():(out/"validation.json").write_text(json.dumps(state,indent=2)+"\n")
    state["gem5_sha256"]=hashlib.sha256((ROOT/"vendor/gem5-pim/build/X86/gem5.opt").read_bytes()).hexdigest()
    save()
    try:
        for mode in ("slow","fast"):
            directory=out/mode;directory.mkdir()
            command=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","llama-idle-"+mode,
                "--timeout","90","--seed","7","--",
                str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),"--outdir="+str(directory/"m5out"),
                "tests/gem5_dla_probe.py","--model","gpt2_small","--capacity","64",
                "--hardware","configs/hardware/gpu_trace_512.json","--mode","paise",
                "--idle-gap-ticks","50001999"]
            if mode=="slow":command+=["--disable-idle-skip"]
            checked=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
            (directory/"runner.log").write_text(checked.stdout+checked.stderr)
            if checked.returncode:raise RuntimeError(mode+" idle check failed")
            raw=Path(next(s.split("=",1)[1] for s in checked.stdout.splitlines() if s.startswith("RUN_DIRECTORY=")))
            text=(raw/"stdout.log").read_text()
            clock=next(s for s in text.splitlines() if s.startswith("PAISE_MEMORY "))
            counters={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",clock)}
            assert counters["backend_cycles"]==counters["gem5_cycles"]>0
            state["runs"][mode]=dict(directory=str(directory.relative_to(ROOT)),raw=str(raw.relative_to(ROOT)),
                counters=counters,command=command,wall_seconds=json.loads((raw/"metadata.json").read_text())["wall_seconds"])
            save()
        slow,fast=[json.loads((out/m/"result.json").read_text()) for m in ("slow","fast")]
        assert slow["passed"] and fast["passed"]
        for key in ("start_tick","end_tick","simulated_ticks","exclusive_intervals_sum_ticks","components"):
            assert slow["timing"][key]==fast["timing"][key],key+" changed"
        left=np.load(out/"slow/numerical.npz");right=np.load(out/"fast/numerical.npz")
        assert left.files==right.files
        assert all(np.array_equal(left[k],right[k]) for k in left.files)
        slow_counts=state["runs"]["slow"]["counters"];fast_counts=state["runs"]["fast"]["counters"]
        assert slow_counts["idle_skipped_cycles"]==0 and fast_counts["idle_skipped_cycles"]>0
        assert {k:v for k,v in slow_counts.items() if k!="idle_skipped_cycles"}=={
            k:v for k,v in fast_counts.items() if k!="idle_skipped_cycles"}
        assert state["gem5_sha256"]==hashlib.sha256((ROOT/"vendor/gem5-pim/build/X86/gem5.opt").read_bytes()).hexdigest()
        state.update(status="passed",passed=True,numerical_bitwise_equal=True,timeline_bitwise_equal=True,
                     original_counter_equal=True,skipped_cycles=fast_counts["idle_skipped_cycles"])
        save();print("IDLE_EQUIVALENCE_PASSED",out);return 0
    except (AssertionError,ValueError,RuntimeError,OSError,KeyError,StopIteration) as error:
        state.update(status="failed",passed=False,error=str(error));save()
        print("IDLE_EQUIVALENCE_FAILED",error,file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
