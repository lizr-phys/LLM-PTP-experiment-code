#!/usr/bin/env python3
"""Short native/gem5 Aquabolt mapping and exact-clock checks; no full-model run."""
import datetime,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_m1_suite import sha
def require(condition,message):
    if not condition:raise ValueError(message)

def read(p):return json.loads(p.read_text())
def counts(raw):
    line=next(x for x in (raw/"stdout.log").read_text().splitlines() if x.startswith("PAISE_MEMORY "))
    result={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
    require(result["backend_cycles"]==result["gem5_cycles"]>0,"Backend clock mismatch")
    return result

def main():
    config="configs/hardware/aquabolt_clock_mapping.json"
    hardware=read(ROOT/config)
    binary=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
    gate=read(ROOT/"reports/integration-current.json")
    require(gate["gem5_sha256"]==sha(binary),"First validate baseline integration after relinking")
    require(all(sha(ROOT/k)==v for k,v in gate["bridge_sha256"].items()),"Bridge source changed")
    native=sorted((ROOT/"results").glob("*-paise-aquabolt-native-tests-fixed"))[-1]
    require(read(native/"metadata.json")["exit_code"]==0,"Native CTest has not passed")
    marker=next(x.split("AQUABOLT_MAPPING_RESULT ",1)[1] for x in (native/"stdout.log").read_text().splitlines() if "AQUABOLT_MAPPING_RESULT " in x)
    mapping=json.loads(marker)
    require(mapping["passed"] and mapping["golden_fields"]==14 and mapping["roundtrips"]==40960,"Mapping proof incomplete")
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    parent=ROOT/"results"/("paper-hardware-"+stamp);parent.mkdir(exist_ok=False)
    state=dict(status="running",hardware=hardware,binary_sha256=sha(binary),native_mapping=mapping,
               native_path=str(native.relative_to(ROOT)),runs={},
               paper_reproduction_complete=False,full_model_on_this_hardware_verified=False)
    def save():
        (parent/"validation.json").write_text(json.dumps(state,indent=2)+"\n")
    try:
        cases=[("tensor",["tests/gem5_tensor_probe.py","--hardware",config]),
               ("attention-b1",["tests/gem5_attention_probe.py","--hardware",config,"--batch-size","1","--seed","7"]),
               ("attention-b4",["tests/gem5_attention_probe.py","--hardware",config,"--batch-size","4","--seed","7"])]
        for name,args in cases:
            directory=parent/name;directory.mkdir()
            cmd=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","paise-aquabolt-"+name,
                 "--timeout","90","--config",config,"--",str(binary),"--outdir="+str(directory/"m5out"),*args]
            result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
            (directory/"runner.log").write_text(result.stdout+result.stderr)
            paths=[x.split("=",1)[1] for x in result.stdout.splitlines() if x.startswith("RUN_DIRECTORY=")]
            require(bool(paths),"Missing raw log")
            raw=Path(paths[-1]);state["runs"][name]=dict(raw=str(raw.relative_to(ROOT)),exit_code=result.returncode)
            save()
            require(result.returncode==0,"Probe failed: "+name)
            clock=counts(raw)
            stats=(directory/"m5out/stats.txt").read_text().splitlines()
            frequency=float(next(x.split()[1] for x in stats if x.startswith("simFreq ")))
            require(frequency==hardware["tick_hz"],"Actual gem5 frequency mismatch")
            state["runs"][name].update(clocks=clock,actual_tick_hz=int(frequency))
            output=(raw/"stdout.log").read_text().splitlines()
            if name=="tensor":
                data=json.loads(next(x.split("GEM5_TENSOR_RESULT ",1)[1] for x in output if x.startswith("GEM5_TENSOR_RESULT ")))
                require(data["passed"] and data["max_abs_error"]<=.001 and data["resident_alignment_max_abs_error"]<=.0001,"Tensor numerical failure")
            else:
                data=read(directory/"attention-result.json")
                batch=1 if name.endswith("b1") else 4
                expected_rows=4096 if batch==1 else 12288
                require(data["passed"] and data["max_as_error"]<=.001 and data["max_av_error"]<=.001,"Attention numerical failure")
                require(data["loads"]["V"]["physical_shape"]==[expected_rows,256],"AV physical capacity mismatch")
                require(data["tick_hz"]==hardware["tick_hz"] and data["mapping"]=="Scheme9","Wrong active configuration")
            state["runs"][name]["result"]=data;save()
        state.update(status="passed",exact_pim_hz=hardware["tick_hz"]//hardware["pim"]["cycle_ticks"],
            implemented_and_validated=["native Fig13 physical address mapping","1.2GHz event/backend synchronization",
                                       "resident nonzero GEMV and masked RMW","B1/B4 nonzero AS-softmax-AV"],
            limitations=["GPU/host costs uncalibrated","Capacity is diagnostic, not an interpretation of paper 6GB/8GB ambiguity",
                         "Inherited DRAM timing cycle counts are not author calibration","No full pretrained run on this hardware"])
    except (ValueError,KeyError,OSError,StopIteration) as error:
        state.update(status="failed",error=str(error));save()
        print("PAPER_HARDWARE_FAILED",error,parent,flush=True);return 1
    save()
    (ROOT/"reports/paper-hardware-current.json").write_text(json.dumps(state,indent=2)+"\n")
    print("PAPER_HARDWARE_PASSED",parent,flush=True);return 0
if __name__=="__main__":raise SystemExit(main())
