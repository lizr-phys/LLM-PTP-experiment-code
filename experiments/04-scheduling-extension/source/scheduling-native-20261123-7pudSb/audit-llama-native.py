"""Qualify native comparisons while excluding offline calibration from serving totals."""
import json
from pathlib import Path
import sys


def audit(case):
    receipt = case/"comparison.json"
    if not receipt.is_file() or (case.with_suffix(".exit")).read_text().strip()!="0":
        raise ValueError(f"Native comparison is incomplete: {case}")
    raw=json.loads(receipt.read_text())
    if raw["status"]!="passed":
        raise ValueError("No successful complete comparison")
    tick_hz=raw["tick_hz"]
    baseline=raw["arms"]["manuscript-ema"]
    candidate=raw["arms"]["dual-prefix"]
    for arm in (baseline,candidate):
        if sum(arm["components_ticks"].values())!=arm["total_ticks"]:
            raise ValueError("Exclusive native ledger does not close")
    steps=raw["config"]["steps"]
    layers=raw["config"]["layers"]
    if (raw["output_tokens"],candidate["native_checks"])!=(raw["config"]["batch"]*steps,2*steps*layers):
        raise ValueError("The candidate did not process the complete prescribed task")
    old_ticks=baseline["total_ticks"]
    new_ticks=candidate["total_ticks"]
    ratio=old_ticks/new_ticks
    # Baseline measured_admission_cpu_ns is the offline PAISE rule compilation.
    # The candidate value is its Python lookup and route construction after compilation.
    # Leave the unmeasured baseline install cost at zero in the conservative sensitivity.
    additional=candidate["measured_admission_cpu_ns"]*tick_hz/1e9
    return dict(status="passed", case=case.name, batch=raw["config"]["batch"],
                context=raw["config"]["context"], steps=steps, layers=layers,
                tasks=raw["output_tokens"], argmax_matches=raw["argmax_identical"],
                maximum_logit_delta=raw["maximum_logit_delta"],
                baseline_device_ms=old_ticks*1e3/tick_hz, candidate_device_ms=new_ticks*1e3/tick_hz,
                baseline_pim_checks=baseline["native_checks"], candidate_pim_checks=candidate["native_checks"],
                speedup_device_cold=ratio, latency_reduction_device_cold=1-1/ratio,
                sensitivity_with_only_candidate_install_ratio=old_ticks/(new_ticks+additional),
                candidate_lookup_and_construct_cpu_ns=candidate["measured_admission_cpu_ns"],
                baseline_offline_compiler_cpu_ns=baseline["measured_admission_cpu_ns"],
                main_metric_scope="Native PIM plus GPU architecture, modeled scheduler, installation and all ledgered device costs.",
                host_control_scope="Offline calibration excluded on both sides. Baseline runtime install unmeasured in this driver.")


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

