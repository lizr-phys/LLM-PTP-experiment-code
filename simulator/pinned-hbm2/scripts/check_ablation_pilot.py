#!/usr/bin/env python3
"""Independent raw-checkpoint checks for the all-GPU attention trajectory."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests")]
from paise.pretrained import GPT2Weights
from gpt2_independent_reference import full_reference
def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);a=p.parse_args()
    study=Path(a.study);plan=json.loads((study/"plan.json").read_text())
    out=study/"independent-reference";out.mkdir(exist_ok=False)
    start=time.monotonic();weights=GPT2Weights(ROOT/plan["weights_dir"])
    state=json.loads((study/"study.json").read_text())
    checks=[];cross=[];all_ok=True
    for batch in plan["batches"]:
        path=Path(state["cases"][f"b{batch}-AB"]["out"])
        result=json.loads((path/"result.json").read_text())
        if result["decisions"].get("pim",0):raise ValueError("independent GPU reference requires all-GPU placement")
        with np.load(path/"numerical.npz",allow_pickle=False) as arrays:
            for step in (0,7,15):
                ids=np.concatenate((arrays["prompt"],arrays["tokens"][:step].T),axis=1)
                ref=full_reference(ids,weights)
                entry=dict(batch=batch,step=step,context=ids.shape[1],tensors={})
                ok=True
                for name,expected in (("logits",ref["logits"][:,-1,:]),
                                      ("hidden",ref["hidden"][:,-1,:]),
                                      ("k",ref["k"]),("v",ref["v"])):
                    actual=(arrays[name][step] if name in ("logits","hidden") else arrays[name][...,:ids.shape[1],:])
                    diff=actual.astype(np.float32)-expected.astype(np.float32)
                    maximum=float(np.max(np.abs(diff)))
                    relative=float(np.linalg.norm(diff.ravel())/max(1e-12,float(np.linalg.norm(expected.astype(np.float32).ravel()))))
                    passed=maximum<=.25 and relative<=.02
                    entry["tensors"][name]=dict(max_abs=maximum,relative_l2=relative,
                        abs_tolerance=.25,relative_tolerance=.02,passed=passed,
                        bitwise_equal=actual.tobytes()==expected.tobytes())
                    ok=ok and passed
                entry["tokens_equal"]=bool(np.array_equal(np.argmax(ref["logits"][:,-1,:],axis=-1),arrays["tokens"][step]))
                entry["passed"]=bool(ok and entry["tokens_equal"]);all_ok=all_ok and entry["passed"]
                checks.append(entry);print("INDEPENDENT_REFERENCE",batch,step,entry["passed"],flush=True)
            for arm in plan["arms"]:
                other=Path(state["cases"][f"b{batch}-{arm['id']}"]["out"])/"numerical.npz"
                with np.load(other,allow_pickle=False) as candidate:
                    equal={n:bool(candidate[n].dtype==arrays[n].dtype and candidate[n].shape==arrays[n].shape and
                                  candidate[n].tobytes()==arrays[n].tobytes())
                           for n in ("prompt","tokens","logits","hidden","k","v")}
                cross.append(dict(batch=batch,arm=arm["id"],equal=equal))
                all_ok=all_ok and all(equal.values())
    report=dict(status="passed" if all_ok else "failed",scope="Independent dense raw-checkpoint reference at first/window/final steps plus all-arm full-bitwise equality",
        checks=checks,cross_arm=cross,tolerances_unchanged=True,wall_seconds=time.monotonic()-start,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ("scripts/check_ablation_pilot.py","tests/gpt2_independent_reference.py","src/paise/pretrained.py")})
    (out/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    raise SystemExit(0 if all_ok else 1)
if __name__=="__main__":main()

