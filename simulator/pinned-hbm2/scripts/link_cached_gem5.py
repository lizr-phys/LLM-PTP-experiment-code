#!/usr/bin/env python3
"""Finish an interrupted link using the exact recorded SCons command."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];VENDOR=ROOT/"vendor/gem5-pim"
def main():
    command=json.loads((ROOT/"reports/gem5-link-command.json").read_text())
    assert command[0] in ("g++","/usr/bin/g++")
    target=command[command.index("-o")+1]
    assert (VENDOR/target).resolve()==VENDOR/"build/X86/gem5.opt"
    pairs=[("src/dev/pim/pim_ctrl.cc","dev/pim/pim_ctrl.o"),
           ("src/dev/pim/pim_ctrl.hh","dev/pim/pim_ctrl.o"),
           ("src/mem/pimsim.cc","mem/pimsim.o"),("src/mem/pimsim.hh","mem/pimsim.o"),
           ("src/mem/pimsim_wrapper.cc","mem/pimsim_wrapper.o"),
           ("src/mem/PIMSim.py","mem/PIMSim.py.o"),
           ("src/mem/PIMSim.py","python/_m5/param_PIMSim.o"),
           ("src/mem/pimsim.hh","python/_m5/param_PIMSim.o"),
           ("src/mem/pimsim.hh","dev/pim/pim_ctrl.o"),
           ("src/mem/pimsim_wrapper.hh","mem/pimsim_wrapper.o"),
           ("ext/pimsim/PIMSimulator/src/SystemConfiguration.h","mem/pimsim_wrapper.o")]
    proof=[]
    for source,obj in pairs:
        s=VENDOR/source;o=VENDOR/"build/X86"/obj
        if s.stat().st_mtime_ns>o.stat().st_mtime_ns:
            raise RuntimeError("Object predates source; use SCons first: "+source)
        proof.append(dict(source=source,object=obj,source_sha256=hashlib.sha256(s.read_bytes()).hexdigest()))
    lib=ROOT/"build/backend/lib/libpimsim.a"
    for s in [ROOT/"src/pim/tensor_backend.cpp",ROOT/"src/pim/tensor_backend.h",
              VENDOR/"ext/pimsim/PIMSimulator/src/tests/PIMKernel.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/tests/PIMKernel.h",VENDOR/"ext/pimsim/PIMSimulator/src/Bank.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/AddressMapping.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/MultiChannelMemorySystem.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/MultiChannelMemorySystem.h",
              VENDOR/"ext/pimsim/PIMSimulator/src/MemorySystem.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/MemorySystem.h",
              VENDOR/"ext/pimsim/PIMSimulator/src/MemoryController.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/MemoryController.h",
              VENDOR/"ext/pimsim/PIMSimulator/src/CommandQueue.cpp",
              VENDOR/"ext/pimsim/PIMSimulator/src/CommandQueue.h",
              VENDOR/"ext/pimsim/PIMSimulator/src/SystemConfiguration.h",
              VENDOR/"ext/pimsim/PIMSimulator/src/tests/KernelAddrGen.cpp"]:
        if s.stat().st_mtime_ns>lib.stat().st_mtime_ns:raise RuntimeError("Rebuild backend library: "+str(s))
    (ROOT/"reports/cached-link-input-proof.json").write_text(json.dumps(proof,indent=2))
    print("Completing exact SCons link; no source generation skipped for modified bridge inputs",flush=True)
    return subprocess.run(command,cwd=VENDOR).returncode
if __name__=="__main__":raise SystemExit(main())
