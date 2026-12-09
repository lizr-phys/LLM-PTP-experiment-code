#!/usr/bin/env python3
"""Check simulation evidence separately from the historical paper-reproduction gate."""
import argparse,hashlib,json
from pathlib import Path
from run_m1_suite import source_fingerprint

ROOT=Path(__file__).resolve().parents[1]
PAPER_REQUIRED=(
    "guest_to_pim_numerical_bridge","pim_to_guest_numerical_bridge",
    "single_clock_asynchronous_completion","memory_transaction_split_or_matched_layout",
    "calibrated_mi100_gpu_execution","gpt2_pretrained_decoding_numerical_reference",
    "paper_configuration_discrepancies_resolved",
)
def read(path):return json.loads(path.read_text()) if path.is_file() else {}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verified(files):
    return bool(files) and all((ROOT/p).resolve().is_relative_to(ROOT) and
        (ROOT/p).is_file() and sha(ROOT/p)==digest for p,digest in files.items())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=("simulation","paper"),default="simulation")
    parser.add_argument("--evidence",type=Path)
    args=parser.parse_args()
    if args.scope=="paper":
        evidence=read(args.evidence or ROOT/"configs/integration-evidence.json")
        checks={}
        for name in PAPER_REQUIRED:
            entry=evidence.get(name,{})
            files=entry.get("artifacts",[])
            checks[name]=entry.get("validated") is True and bool(files) and all(
                (ROOT/p).resolve().is_relative_to(ROOT) and (ROOT/p).is_file() for p in files)
        note="Historical paper contract: file existence does not establish paper performance reproduction."
    else:
        evidence=read(args.evidence or ROOT/"reports/llama-simulation-current.json")
        gate=read(ROOT/"reports/integration-current.json")
        checks={
            "completed_full_llama_three_mode_validation":evidence.get("status")=="passed" and
                evidence.get("llama_full_shape_passed") is True and evidence.get("comparison",{}).get("passed") is True,
            "ideal_preserves_results":evidence.get("comparison",{}).get("ideal_bitwise_equal") is True,
            "integration_nonzero_data":gate.get("integrated_nonzero_gemv_passed") is True and
                gate.get("resident_nonuniform_gemv_passed") is True,
            "exclusive_idle_equivalence":evidence.get("idle_equivalence",{}).get("passed") is True,
            "full_capacity_attention":evidence.get("full_capacity_attention_passed") is True,
            "second_hardware_attention":evidence.get("half_bandwidth_attention_passed") is True,
            "current_physics_sources":bool(evidence.get("source_fingerprint")) and
                evidence.get("source_fingerprint")==source_fingerprint(),
            "current_bridge_and_binary":verified(evidence.get("bridge_sha256",{})) and
                bool(evidence.get("gem5_sha256")) and
                sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt")==evidence.get("gem5_sha256")==gate.get("gem5_sha256"),
            "evidence_checksums":verified(evidence.get("artifact_sha256",{})),
        }
        note=("Ready means usable for experiments within the declared GPU resource/DLA SIMT/PIM model. "
              "It does not assert native MI100 accuracy or the original paper speedup. "
              "Physical-device measurements are not required for this simulation scope.")
    ready=all(checks.values())
    print(json.dumps(dict(scope=args.scope,stage2_ready=ready,
        M1_ready_under_declared_simulation_model=ready if args.scope=="simulation" else None,
        checks=checks,missing=[k for k,v in checks.items() if not v],note=note),
        ensure_ascii=False,indent=2))
    return 0 if ready else 2
if __name__=="__main__":raise SystemExit(main())
