#!/usr/bin/env python3
"""Run actual coherent SE and nonuniform resident tests, then publish the gate."""
import argparse,datetime,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout",type=int,default=120);args=parser.parse_args()
    if sys.platform!="linux":parser.error("Run on Ubuntu")
    if args.timeout<=0:parser.error("Positive timeout required")
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%dT%H%M%S%f")
    output=ROOT/"results"/("integration-"+stamp);output.mkdir(parents=True,exist_ok=False)
    binary=str(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")
    guest=str(ROOT/"build/backend/guest_gemv")
    cases=[
        ("cached-small",["configs/gem5/integration_se.py","--binary="+guest,"--rows=64","--cols=256"]),
        ("cached-large",["configs/gem5/integration_se.py","--binary="+guest,"--rows=128","--cols=512"]),
        ("slowbus-small",["configs/gem5/integration_se.py","--binary="+guest,"--rows=64","--cols=256",
                          "--bus-width=8","--bus-clock=1GHz"]),
        ("negative",["configs/gem5/integration_se.py","--binary="+str(ROOT/"build/backend/mmio_negative_test")]),
        ("tensor-baseline",["tests/gem5_tensor_probe.py","--hardware","configs/hardware/baseline.json"]),
        ("tensor-half",["tests/gem5_tensor_probe.py","--hardware","configs/hardware/half_bandwidth.json"])]
    records={};report=dict(status="running",runs=records)
    for label,arguments in cases:
        command=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","m1-e2e-"+label,
                 "--timeout",str(args.timeout),"--",binary,"--outdir="+str(output/label),*arguments]
        print("VALIDATION_CASE",label,flush=True)
        process=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
        (output/(label+".log")).write_text(process.stdout+process.stderr)
        logs=[line.split("=",1)[1] for line in process.stdout.splitlines() if line.startswith("RUN_DIRECTORY=")]
        records[label]=dict(exit_code=process.returncode,directory=logs[-1] if logs else None)
        (output/"validation.json").write_text(json.dumps(report,indent=2))
        if process.returncode:
            report.update(status="failed",failed_case=label)
            (output/"validation.json").write_text(json.dumps(report,indent=2))
            print("VALIDATION_FAILED",output,flush=True);return 1
    command=[sys.executable,str(ROOT/"scripts/verify_integration.py"),
             *[records[label]["directory"] for label in ["cached-small","cached-large","slowbus-small"]],
             "--tensor-runs",records["tensor-baseline"]["directory"],records["tensor-half"]["directory"]]
    verify=subprocess.run([sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","m1-e2e-integration-gate",
                           "--timeout","30","--",*command],cwd=ROOT,capture_output=True,text=True)
    (output/"gate.log").write_text(verify.stdout+verify.stderr)
    report.update(status="passed" if verify.returncode==0 else "failed",gate_exit_code=verify.returncode)
    (output/"validation.json").write_text(json.dumps(report,indent=2))
    print("VALIDATION_RESULT",output,report["status"],flush=True);return verify.returncode
if __name__=="__main__":raise SystemExit(main())
