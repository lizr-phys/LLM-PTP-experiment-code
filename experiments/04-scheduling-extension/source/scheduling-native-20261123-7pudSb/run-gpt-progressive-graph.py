"""Run pretrained GPT-2 with a compiled sequence of progressive prefix installs."""
from argparse import ArgumentParser
import json
from pathlib import Path
from runpy import run_path

import numpy as np

HERE = Path(__file__).resolve().parent
LATE = run_path(str(HERE / "audit-gpt-progressive-late-layout.py"))
GPT = LATE["GPT"]
BASE = GPT["BASE"]
NAMES = BASE["NAMES"]
ROOT = HERE / "gpt-progressive-prefix"
REFERENCE = HERE / "gpt-c512-r64"
B,C,R = (GPT[k] for k in ("BATCH","CONTEXT","STEPS"))
read = GPT["read"]
write = GPT["write"]
check_timeline = BASE["core"]["check_timeline"]


class StagedNumeric(LATE["ProgressivePrefix"], BASE["NumericPrefix"]):
    """Reuse real layout installation and the qualified packed FP16 arithmetic."""


def selected_schedule(n, witness, spec):
    schedule = read(ROOT/"compiled-lookup.json")
    if schedule["status"] != "passed" or not schedule["precompiled_decisions"]:
        raise ValueError("The numerical replay must use the sealed staged plan")
    choice, = [r for r in schedule["scenarios"] if r["fixed_cpu_share_pct"] == 0]
    trial = choice["per_input"][n-1]
    ticks = choice["charged_per_layer_ticks"]
    if (witness["status"] != "passed" or any(r["install_ticks"]>schedule["layer_install_ticks"]
                                            for r in witness["installs"])):
        raise ValueError("The existing staged timing cannot price the tested late layout")
    installs = {r["step"]:r["added"] for r in trial["promotions"]}
    active = tuple(r["active"] for r in trial["prefix_prices"])
    if len(active) != R or active[-1] != spec.layers or max(active) != sum(installs.values()):
        raise ValueError("The precompiled schedule missed a layer or decode position")
    geometry = tuple({l: dict.fromkeys(NAMES.values(),"pim" if l<k else "gpu")
                      for l in range(spec.layers)} for k in active)
    return installs, geometry, trial, ticks, schedule


def run(n):
    if (HERE/"gpt-progressive-late-layout.exit").read_text().strip() != "0":
        raise ValueError("Require a completed late native layout check")
    original = REFERENCE/f"input-{n}"
    ref = read(original/"comparison.json")
    provenance = read(original/"config.json")
    out = ROOT / f"numeric-input-{n}"
    out.mkdir()
    prompt_file = HERE/"gpt-text/fixed-inputs.npy" if n == 1 else original/"prompts.npy"
    if GPT["digest"](prompt_file)!=provenance["prompts"]["token_file_sha256"]:
        raise ValueError("The paired numeric prompt changed")
    prompt = np.load(prompt_file,allow_pickle=False)
    cfg = read(LATE["FROZEN"].full.BASELINE)
    weights = BASE["GPT2Weights"](BASE["ROOT"]/cfg["weights_dir"])
    if weights.sha256 != provenance["model_checkpoint_sha256"]:
        raise ValueError("The paired GPT-2 weights changed")
    spec = BASE["SPECS"]["gpt2_small"]
    hw = BASE["Hardware"](BASE["HARDWARE"])
    setup, native, _ = GPT["measure_probes"](REFERENCE)
    witness = read(ROOT/"late-layout-native.json")
    installs, geometry, trial, layer_price, schedule = selected_schedule(n,witness,spec)
    dispatch = round(schedule["host_decision_p95_ns"]*hw.tick_hz/1e9)
    reference = [json.loads(line) for line in (original/"ema-graph.jsonl").read_text().splitlines()]
    if len(reference) != R or any(r["suppressed_eos"] for r in reference):
        raise ValueError("The baseline must be a complete matched greedy request")
    model = GPT["Transformer"](spec,weights=weights)
    cache = GPT["KVCache"](spec,B,C+R-1)
    prompt_ticks = GPT["prep"](model,hw,cache,prompt)
    digest = LATE["FROZEN"].full.digest
    key = digest(cache.k[...,:C-1,:],cache.v[...,:C-1,:])
    if key != provenance["prompt_kv_sha256"] or prompt_ticks != ref["prompt_ticks"]:
        raise ValueError("Pretrained numeric prefix or timing differs")
    backend = BASE["helper"].ReconstructionBackend(hw,BASE["ROOT"])
    stats = BASE["Statistics"](backend)
    priors = BASE["read_profiles"](BASE["KNOWN"]/"native-gpt")[(spec.name,B,C)]
    profiles = tuple(priors[512][op] for op in NAMES)
    if sum(p.rows for p in profiles)*spec.layers>hw.pim["data_rows"]:
        raise ValueError("Promotion itinerary exceeds physical capacity")
    exe = StagedNumeric(spec,hw,backend,stats,"paise",B,C-1,"as_av",cache.capacity,
                        frontend="atu_forward",output_path="active",atu_parameters=cfg["atu_parameters"],
                        verify_pim=False,profiles=profiles,prefix_tokens=C-1,read_only=NAMES.values())
    model.exec = exe
    candidate_ticks = old_ticks = sum(prompt_ticks.values())
    worst = 0.
    token = prompt[:,-1:]
    emitted = []
    tally = 0
    try:
        with (out/"graph.jsonl").open("x") as log:
            for step, prior in enumerate(reference,start=1):
                candidate_ticks += dispatch
                added = installs.get(step,0)
                stats.events.clear()
                priced_layout = {}
                if added:
                    priced_layout = exe.install_next(cache,added)
                    if sum(priced_layout.values())>added*setup:
                        raise ValueError("Reconstructed installation exceeds the witness budget")
                    candidate_ticks += added*layer_price
                worst = max(worst,candidate_ticks/old_ticks-1)
                start = backend.now()
                stats.events.clear()
                exe.calls.clear()
                exe.plan = geometry[step-1]
                exe.set_phase("decode",step-1)
                if cache.length != C+step-2:
                    raise ValueError("Unexpected decode context after staged admission")
                values=model.forward(token,cache)
                GPT["check_decode_workload"]([r|{"token":0} for r in exe.calls],spec,1,C+step-1,B)
                if not np.isfinite(values).all():
                    raise ValueError("Staged numerical graph produced invalid logits")
                token=values.argmax(-1).astype(np.int32)
                phases=check_timeline(stats.events,start,backend.now())
                candidate_ticks += sum(phases.values())+native*exe.active_layers
                old_ticks += sum(prior["phases_ticks"].values())
                worst=max(worst,candidate_ticks/old_ticks-1)
                tally += exe.active_layers
                emitted.append(token[:,0].copy())
                receipt=dict(step=step,active_layers=exe.active_layers,output=token[:,0].tolist(),
                             phases_ticks=dict(phases),installation_gpu_phases=dict(priced_layout),
                             staged_total_ticks=candidate_ticks,original_total_ticks=old_ticks)
                log.write(json.dumps(receipt)+"\n")
                log.flush()
                print(f"STAGED input={n} step={step}/{R} layers={exe.active_layers}",flush=True)
                if step<R and np.any(token == BASE["EOS"]):
                    raise ValueError("A staged request ended before the equal-size R64 comparison")
                model.last_attention.clear()
    finally:
        backend.close()
    observed = 1-candidate_ticks/old_ticks
    if (digest(cache.k[...,:C-1,:],cache.v[...,:C-1,:]) != key
            or old_ticks != ref["original_request_ticks"] or abs(observed-trial["final_reduction"])>1e-12
            or abs(worst-trial["worst_stop_regression"])>1e-12
            or exe.split_counts != dict.fromkeys(NAMES,tally) or exe.exact_checks != 4):
        raise ValueError("The staged run disagrees with the independently compiled ledger")
    a = np.stack([r["emitted"] for r in reference],axis=1)
    b = np.stack(emitted,axis=1)
    summary = dict(status="passed", scope="Full pretrained staged numerical graph with sampled PIM and startup prices",
                   case=n,batch=B,context=C,steps=R,layers=spec.layers,output_positions_per_arm=B*R,
                   measured_packed_operations=2*tally,
                   original_request_ticks=old_ticks,staged_request_ticks=candidate_ticks,
                   reduction=observed,largest_early_termination_regression=worst,eos_suppressed=0,
                   equal_positions=int(np.count_nonzero(a==b)),
                   equal_sequences=int(np.count_nonzero((a==b).all(axis=1))),
                   charged_control_lookup_ticks=dispatch,charged_layer_install_ticks=layer_price,
                   host_setup_distribution="Hypothetical layer-proportional charge of the original cold load stress",
                   native_witness_sha256=GPT["digest"](ROOT/"late-layout-native.json"),
                   compiled_schedule_sha256=GPT["digest"](ROOT/"compiled-lookup.json"),
                   initial_prompt_kv_sha256=key)
    write(out/"comparison.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=int,choices=(1,2),required=True)
    run(parser.parse_args().input)
