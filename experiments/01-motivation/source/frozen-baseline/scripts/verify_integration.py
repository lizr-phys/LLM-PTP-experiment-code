#!/usr/bin/env python3
"""Create a nonzero MMIO gate only from completed, distinct-size actual SE logs."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BRIDGE_INPUTS=["tests/guest_gemv.c","configs/gem5/integration_se.py",
 "src/pim/tensor_backend.cpp","src/pim/tensor_backend.h",
 *["vendor/gem5-pim/"+p for p in ["src/mem/PIMSim.py","src/mem/pimsim.cc",
 "src/mem/pimsim.hh","src/mem/pimsim_wrapper.cc","src/mem/pimsim_wrapper.hh",
 "src/dev/pim/PIMCtrl.py","src/dev/pim/pim_ctrl.cc","src/dev/pim/pim_ctrl.hh",
 "ext/pimsim/PIMSimulator/src/tests/PIMKernel.cpp","ext/pimsim/PIMSimulator/src/tests/PIMKernel.h",
 "ext/pimsim/PIMSimulator/src/Bank.cpp",
 "ext/pimsim/PIMSimulator/src/AddressMapping.cpp",
 "ext/pimsim/PIMSimulator/src/MultiChannelMemorySystem.cpp",
 "ext/pimsim/PIMSimulator/src/MultiChannelMemorySystem.h",
 "ext/pimsim/PIMSimulator/src/MemorySystem.cpp",
 "ext/pimsim/PIMSimulator/src/MemorySystem.h",
 "ext/pimsim/PIMSimulator/src/MemoryController.cpp",
 "ext/pimsim/PIMSimulator/src/MemoryController.h",
 "ext/pimsim/PIMSimulator/src/CommandQueue.cpp",
 "ext/pimsim/PIMSimulator/src/CommandQueue.h",
 "ext/pimsim/PIMSimulator/src/Rank.cpp",
 "ext/pimsim/PIMSimulator/src/Rank.h",
 "ext/pimsim/PIMSimulator/src/PIMRank.cpp",
 "ext/pimsim/PIMSimulator/src/SystemConfiguration.h",
 "ext/pimsim/PIMSimulator/src/tests/KernelAddrGen.cpp"]]]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--tensor-runs",type=Path,nargs="+",required=True)
    a=parser.parse_args();records=[];shapes=set();kernels={}
    for run in a.runs:
        meta=json.loads((run/"metadata.json").read_text());text=(run/"stdout.log").read_text()
        assert meta.get("exit_code")==0 and meta.get("outcome")=="completed",run
        outputs=[json.loads(line.split("GUEST_RESULT ",1)[1]) for line in text.splitlines() if "GUEST_RESULT " in line]
        assert len(outputs)==2 and all(r["passed"] and r["nonzero_outputs"]>0 for r in outputs),run
        for r in outputs:
            assert r["max_abs_error"]<=0.001 and all(r[k]>0 for k in ["load_cycles","compute_cycles","readback_cycles"])
            assert r["end_tick"]>r["start_tick"]
            shape=(r["rows"],r["cols"]);shapes.add(shape);kernels[shape]=r["compute_cycles"]
        line=next(line for line in text.splitlines() if line.startswith("PAISE_MEMORY "))
        counters={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line)}
        assert counters["backend_cycles"]==counters["gem5_cycles"]>0
        assert min(counters[k] for k in ["reads","writes","internal_reads","internal_writes"])>0
        assert "exiting with last active thread context 0" in text
        records.append(dict(directory=str(run.resolve()),results=outputs,counters=counters,
            no_caches="--no-caches" in meta["argv"],sha256=digest(run/"stdout.log")))
    assert len(shapes)>=2 and len(set(kernels.values()))>=2,"Need two actual sizes with different kernel cycles"
    assert any(not r["no_caches"] for r in records),"Cache-coherent DMA test missing"
    tensor_records=[];hardware=set()
    for run in a.tensor_runs:
        meta=json.loads((run/"metadata.json").read_text());output=(run/"stdout.log").read_text()
        assert meta.get("exit_code")==0 and meta.get("outcome")=="completed",run
        line=next(line for line in output.splitlines() if line.startswith("GEM5_TENSOR_RESULT "))
        data=json.loads(line.split("GEM5_TENSOR_RESULT ",1)[1])
        assert data["passed"] and data["max_abs_error"]<=0.001
        assert data["resident_alignment_max_abs_error"]<=0.0001
        assert data["ideal_updates_data_at_zero_time"]
        clock=next(line for line in output.splitlines() if line.startswith("PAISE_MEMORY "))
        counts={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",clock)}
        assert counts["backend_cycles"]==counts["gem5_cycles"]>0
        hardware.add(data["hardware"])
        tensor_records.append(dict(directory=str(run.resolve()),result=data,counters=counts,sha256=digest(run/"stdout.log")))
    assert {"baseline","half_bandwidth"}.issubset(hardware),"Need both actual resident service configurations"
    result=dict(integrated_nonzero_gemv_passed=True,resident_nonuniform_gemv_passed=True,
        tensor_records=tensor_records,records=records,
        gem5_sha256=digest(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),
        bridge_sha256={p:digest(ROOT/p) for p in BRIDGE_INPUTS},
        request_backpressure_observed=any(r["counters"]["request_retries"]>0 for r in records),
        response_backpressure_observed=any(r["counters"]["response_retries"]>0 for r in records))
    (ROOT/"reports/integration-current.json").write_text(json.dumps(result,indent=2))
    print("INTEGRATION_RESULT",json.dumps(result))
if __name__=="__main__":main()
