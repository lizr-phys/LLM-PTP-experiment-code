#!/usr/bin/env python3
"""Run bounded functional A/C checks; never launch gem5 or an LLM experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from paise.layout import Layout
from paise.ptp_address import AddressTranslator, LayoutRouter, GrainTable, TableEntry, WordStore, pim_word_address
from paise.ptp_remap import ActiveShadow
from paise.ptp_resources import WorkLedger


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def functional_case(granularity):
    # Deliberately small test fixture, not an experiment configuration.
    canonical = ((np.arange(4*4*8).reshape(4,4,8)%23)-11).astype(np.float16)/32
    layout = Layout(4,4,8,1,4)
    image = layout.pack(canonical).tobytes()
    grains = (len(image)+granularity-1)//granularity
    table = GrainTable(granularity,{i:TableEntry(i) for i in range(grains)})
    ledger = WorkLedger()
    memory = WordStore((grains+1)*table.words_per_grain,ledger)
    memory.initialize(table,image)
    fabric = ActiveShadow(table,memory,ledger)
    atu = AddressTranslator(LayoutRouter(layout),fabric)
    def functional_only_validator(old,new):
        if old.granularity_bytes != new.granularity_bytes:
            raise ValueError("fixture granularity mismatch")
    # This explicit relocation is a consistency-test fixture, not a proposed M3 layout.
    fabric.prepare({0:grains},functional_only_validator)
    fabric.copy_step(1)
    keys = np.full((4,8),0.125,np.float16)
    atu.kv_update("k",0,keys)
    canonical[:,0,:] = keys
    if fabric.state != "ready":
        fabric.copy_step(table.words_per_grain)
    fabric.activate()
    result = atu.read(0,canonical.nbytes)
    if result != canonical.tobytes():
        raise AssertionError("logical data differs after KV update plus relocation")
    estimate = ledger.estimate()  # unresolved parameters must remain explicit
    if estimate["total_ticks"] is not None:
        raise AssertionError("prototype may not silently invent timing")
    return dict(fixture_granularity_bytes=granularity,shape=list(canonical.shape),
                seed="deterministic arange fixture",mapping_generation=fabric.active.generation,
                bitwise_equal=True,logical_sha256=hashlib.sha256(result).hexdigest(),
                resource_units=ledger.totals(),resource_estimate=estimate,
                footprint=fabric.footprint(),
                diagnostic_location=pim_word_address(fabric.active.resolve(0),0,
                    layout.physical_cols,layout.channels,0),work=ledger.as_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True)
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    contract = json.loads((ROOT/"configs/prototypes/ptp_ac_contract.json").read_text())
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT/"src"))
    checks = [
        ("test-ptp",[sys.executable,"-B","-m","unittest","discover","-s","tests","-p","test_ptp_ac.py","-v"]),
        ("test-column-layout",[sys.executable,"-B","tests/test_paper_column_layout.py","-v"]),
        ("check-layout-hardware",[sys.executable,"-B","tests/test_layout_hardware.py"]),
    ]
    report = dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),
                  status="running",scope="functional prototype validation, no gem5/LLM execution",
                  formal_experiments_started=False,formal_performance_ready=False,
                  python=sys.version,numpy=np.__version__,platform=platform.platform(),
                  git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                  git_status_before=subprocess.check_output(
                      ["git","status","--short"],cwd=ROOT,text=True),
                  contract=contract,checks=[],functional_cases=[])
    source_paths = [
        "src/paise/ptp_resources.py","src/paise/ptp_address.py","src/paise/ptp_remap.py",
        "tests/test_ptp_ac.py","scripts/validate_ptp_ac.py",
        "configs/prototypes/ptp_ac_contract.json","src/paise/layout.py",
        "src/paise/backend.py","src/paise/statistics.py","src/pim/tensor_backend.cpp",
    ]
    report["source_sha256"]={p:sha(ROOT/p) for p in source_paths}
    try:
        for name,command in checks:
            began = time.monotonic()
            run = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,
                                 text=True,timeout=60)
            log = run.stdout+run.stderr
            (out/(name+".log")).write_text(log)
            count = re.search(r"Ran (\d+) tests?",log)
            report["checks"].append(dict(name=name,command=command,exit_code=run.returncode,
                wall_seconds=time.monotonic()-began,tests_run=int(count.group(1)) if count else None,
                log=name+".log"))
            if run.returncode:
                raise RuntimeError(f"{name} failed; see its preserved log")
        for granularity in (32,16384):
            case = functional_case(granularity)
            work = case.pop("work")
            work_path = out/f"functional-work-{granularity}.json"
            work_path.write_text(json.dumps(work,indent=2)+"\n")
            case["work_file"] = work_path.name
            case["work_sha256"] = sha(work_path)
            report["functional_cases"].append(case)
        report["status"]="passed"
    except Exception as error:
        report["status"]="failed"
        report["error"]=repr(error)
    finally:
        report["host_wall_seconds"]=time.monotonic()-start
        (out/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(status=report["status"],output=str(out),
                         checks=report["checks"],timing="unresolved; no performance result"),indent=2))
    return 0 if report["status"]=="passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

