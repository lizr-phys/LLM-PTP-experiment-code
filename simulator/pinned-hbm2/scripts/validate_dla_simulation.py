#!/usr/bin/env python3
"""Bounded pure-simulation suite: DLA numerical microbench and gem5 attention."""
import argparse,csv,datetime,hashlib,json,os,re,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--timeout",type=int,default=45)
    p.add_argument("--budget-seconds",type=int,default=180)
    a=p.parse_args()
    if sys.platform!="linux":p.error("Run on Ubuntu")
    if not 1<=a.timeout<=90 or not 1<=a.budget_seconds<=300:p.error("This is a bounded short suite")
    out=(ROOT/a.output_dir).resolve()
    if not out.is_relative_to(ROOT):p.error("Output stays in PAISE")
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    state=dict(status="running",records=[],started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        arguments=vars(a),scope="pure trace-model checks and 12-head two-token attention; no full LLM",
        native_gfx9_isa=False,full_model_decoding_verified=False,paper_performance_reproduced=False)
    def save():
        (out/"validation.json").write_text(json.dumps(state,indent=2)+"\n")
    def run(name,cmd,metadata):
        remaining=a.budget_seconds-(time.perf_counter()-start)
        if remaining<=0:raise RuntimeError("Suite budget exhausted")
        record=dict(name=name,command=cmd,**metadata)
        state["records"].append(record);save()
        begin=time.perf_counter()
        with (out/(name+".stdout.log")).open("w") as stdout,(out/(name+".stderr.log")).open("w") as stderr:
            try:
                proc=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),
                    stdout=stdout,stderr=stderr,timeout=min(a.timeout,remaining))
                record["exit_code"]=proc.returncode
            except subprocess.TimeoutExpired:
                record.update(exit_code=124,timed_out=True)
        record["wall_seconds"]=time.perf_counter()-begin;save()
        if record["exit_code"]!=0:raise RuntimeError("Stage failed: "+name)
        return record
    try:
        gate=read(ROOT/"reports/integration-current.json")
        exe=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
        if digest(exe)!=gate["gem5_sha256"]:raise RuntimeError("Existing integration binary gate mismatch")
        for name,want in gate["bridge_sha256"].items():
            if digest(ROOT/name)!=want:raise RuntimeError("Existing integration bridge changed: "+name)
        state["binary_sha256"]=digest(exe)
        rows=[]
        for bandwidth in [512,256]:
            config=f"configs/hardware/gpu_trace_{bandwidth}.json"
            micro=out/f"dla-{bandwidth}"
            run(f"dla-{bandwidth}",[sys.executable,"scripts/run_dla_sim.py","--hardware",config,
                "--output-dir",str(micro)],dict(hardware=config,kind="microbenchmark"))
            result=read(micro/"result.json")
            if not result["passed"] or result["numerical_checks"]!=15:raise RuntimeError("Microbenchmark incomplete")
            for mode in ["gpu_only","paise","ideal"]:
                directory=out/f"{mode}-{bandwidth}"
                directory.mkdir()
                cmd=[str(exe),"--outdir="+str(directory/"m5out"),"tests/gem5_dla_probe.py",
                     "--hardware",config,"--mode",mode,"--seed","7"]
                record=run(f"{mode}-{bandwidth}",cmd,dict(hardware=config,mode=mode,kind="gem5_attention"))
                data=read(directory/"result.json")
                if not data["passed"] or not all(c["nonzero_output"]>0 for c in data["checks"]):
                    raise RuntimeError("Nonzero gem5 result failed")
                if mode!="gpu_only":
                    text=(out/f"{mode}-{bandwidth}.stdout.log").read_text()
                    match=re.search(r"PAISE_MEMORY (.*)",text)
                    if not match:raise RuntimeError("Backend clock proof missing")
                    clock={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",match[1])}
                    if clock["backend_cycles"]!=clock["gem5_cycles"] or clock["backend_cycles"]<=0:
                        raise RuntimeError("PIM backend advanced out of sync")
                    record["clock"]=clock
                components=data["timing"]["components"]
                row=dict(hardware=f"gpu_trace_{bandwidth}",mode=mode,
                    simulated_ticks=data["timing"]["simulated_ticks"],
                    simulated_seconds=data["timing"]["simulated_seconds"],
                    runtime_dla_ticks=sum(c["duration_ticks"] for c in components if c["phase"]=="decode" and c["category"]=="dla"),
                    initialization_dla_ticks=sum(c["duration_ticks"] for c in components if c["phase"]=="initialization" and c["category"]=="dla"),
                    numerical_max_abs_error=max(max(c["as_error"],c["av_error"]) for c in data["checks"]))
                rows.append(row);record["result"]=row;save()
            canonical=np.load(out/f"gpu_only-{bandwidth}"/"numerical.npz")
            original=np.load(out/f"paise-{bandwidth}"/"numerical.npz")
            ideal=np.load(out/f"ideal-{bandwidth}"/"numerical.npz")
            for name in canonical.files:
                if not np.array_equal(original[name],ideal[name]):
                    raise RuntimeError("PAISE/Ideal numerical mismatch: "+name)
                if np.max(np.abs(canonical[name].astype(np.float32)-original[name].astype(np.float32)))>0.001:
                    raise RuntimeError("GPU/PIM numerical mismatch: "+name)
            state.setdefault("cross_mode",{})[str(bandwidth)]=dict(paise_ideal_bitwise_equal=True,gpu_paise_max_abs_tolerance=0.001)
        for mode in ["gpu_only","paise","ideal"]:
            fast=np.load(out/f"{mode}-512"/"numerical.npz")
            slow=np.load(out/f"{mode}-256"/"numerical.npz")
            if any(not np.array_equal(fast[name],slow[name]) for name in fast.files):
                raise RuntimeError("Hardware parameter changed numerical result")
        with (out/"comparison.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader();writer.writerows(rows)
        state.update(status="passed",passed=True,wall_seconds=time.perf_counter()-start,
            hardware_numerical_equal=True,comparison=rows,
            source_sha256={str(p.relative_to(ROOT)):digest(p) for folder in ["src/paise","configs/hardware"]
                for p in (ROOT/folder).glob("*") if p.suffix in [".py",".json",".ini"]},
            unit_tests_log="results/dla-simulation-20261020/tests-attempt01.log")
        save()
        print("DLA_SIMULATION_PASSED",out,flush=True)
        return 0
    except Exception as error:
        state.update(status="failed",error=str(error),wall_seconds=time.perf_counter()-start)
        save();traceback.print_exc()
        print("DLA_SIMULATION_FAILED",out,flush=True)
        return 1

if __name__=="__main__":raise SystemExit(main())
