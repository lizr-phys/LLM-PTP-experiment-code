"""Launch the second full independent Llama pair on the qualified host build."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from runpy import run_path

HERE=Path(__file__).resolve().parent


def main(out):
    paths=(HERE/"fast-host-small/result.json",HERE/"fast-host-large/result.json",HERE/"fast-host-b8-cross/result.json")
    data=[json.loads(path.read_text()) for path in paths]
    if any(row["status"]!="passed" for row in data):
        raise ValueError("Validated native timing and numeric receipts are required")
    if (data[2]["frozen_capacity"],data[2]["original_mirror"]["layout"])!=(1280,2048):
        raise ValueError("Qualified hardware layouts differ from the paired trial")
    if data[0]["small_cpu_speedup"]<=1 or data[1]["retrospective_cpu_speedup"]<=1:
        raise ValueError("No demonstrated host acceleration for the required workload")
    engine=HERE/"fast-host-build/libpaise_study.so"
    script=run_path(str(HERE/"run-llama-layered.py"))
    script["FROZEN"].full.LIBRARY=engine
    gates={}
    for path in (*paths,engine):
        with path.open("rb") as f:
            gates[str(path)]=file_digest(f,"sha256").hexdigest()
    provenance=out.resolve().with_suffix(".provenance.json")
    expected=dict(seed=88219,weight_seed=62024,layers=32,batch=8,starting_context=1024,
                  steps=32,device_correctness_proof=gates)
    if provenance.exists():
        if json.loads(provenance.read_text())!=expected:
            raise ValueError("Cannot resume with a different qualified device configuration")
    else:
        with provenance.open("x") as f:
            json.dump(expected,f,indent=2)
            f.write("\n")
    script["run"](argparse.Namespace(output=out,seed=88219,weight_seed=62024,
                                     steps=32,layers=32,batch=8,context=1024,chunk=64))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    opts=p.parse_args()
    main(opts.output)

