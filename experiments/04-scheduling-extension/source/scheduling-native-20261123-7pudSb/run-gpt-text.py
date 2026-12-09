"""Compare GPT-2 compact AS with manuscript EMA on fixed natural text."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import monotonic, thread_time_ns

import numpy as np

from paise.model import KVCache

import runpy
study = runpy.run_path(str(Path(__file__).with_name("run-gpt-native.py")))
ROOT, KNOWN, HARDWARE, SPECS, NAMES = [study[key] for key in ("ROOT","KNOWN","HARDWARE","SPECS","NAMES")]
Hardware, StudyBackend, Statistics = [study[key] for key in ("Hardware","StudyBackend","Statistics")]
GPT2Weights = study["GPT2Weights"]
prefix, helper = study["prefix"], study["helper"]
digest_file, check_timeline = study["digest_file"], study["check_timeline"]
read_profiles, Allocation = study["read_profiles"], study["Allocation"]
BATCH, CONTEXT, STEPS = 16, 480, 32


def cross_entropy(logits, tags):
    values = logits[:,0,:].astype(np.float64)
    maximum = values.max(axis=1)
    normalizer = maximum + np.log(np.exp(values-maximum[:,None]).sum(axis=1))
    return normalizer-values[np.arange(BATCH),tags]


def run_arm(model, initial, tokens, targets, plan, path, frontend_params):
    path.mkdir()
    hw = Hardware(HARDWARE)
    active = sum(plan.counts)
    backend = StudyBackend(hw, ROOT, prefix.full.LIBRARY if active else None)
    stats = Statistics(backend)
    try:
        cache = KVCache(model.spec,BATCH,initial.capacity)
        cache.length = initial.length
        np.copyto(cache.k,initial.k)
        np.copyto(cache.v,initial.v)
        exe = prefix.full.CapacityExecutor(model.spec,hw,backend,stats,"paise",BATCH,CONTEXT-1,
                                         "as_av",cache.capacity,frontend="atu_forward",
                                         output_path="active",atu_parameters=frontend_params,
                                         verify_pim=True)
        model.exec = exe
        exe.load_plan(plan,cache,CONTEXT)
        setup = check_timeline(stats.events,0,backend.now())
        began = thread_time_ns()
        exe.next_token(0,CONTEXT)
        if any(profile.capacity < CONTEXT+STEPS-1 for profile,count
               in zip(plan.profiles,plan.counts,strict=True) if count):
            raise ValueError("Single installed plan would expire before output completes")
        install_ns = thread_time_ns()-began
        outputs = []
        steps = []
        totals = Counter()
        started = monotonic()
        with (path/"steps.jsonl").open("x") as stream:
            for step in range(STEPS):
                old = exe.pim_reference_checks
                logits,_,tick = helper.advance(model,exe,cache,tokens,step,install_routes=False)
                actual = exe.pim_reference_checks-old
                if actual != active:
                    raise ValueError("Native query coverage differs from the installed placement")
                quality = cross_entropy(logits,targets[:,step])
                receipt = check_timeline(stats.events,tick,backend.now())
                totals.update(receipt)
                outputs.append(logits.argmax(axis=-1)[:,0])
                row = dict(step=step, context=CONTEXT+step, ticks=backend.now()-tick, parts=receipt,
                           checks=actual, argmax=outputs[-1].tolist(), nll=quality.tolist(),
                           logits_sha256=prefix.full.digest(logits))
                steps.append(row)
                stream.write(json.dumps(row)+"\n")
                stream.flush()
                print(f"TEXT_DECODE {path.name} {step+1}/{STEPS} native={exe.pim_reference_checks} "
                      f"wall={monotonic()-started:.1f}s",flush=True)
        total_ticks = sum(totals.values())+sum(setup.values())
        if total_ticks != backend.now() or exe.pim_reference_checks != active*STEPS:
            raise ValueError("Incomplete cumulative model timings")
        total_nll = sum(sum(row["nll"]) for row in steps)
        total_ns = total_ticks*1e9/hw.tick_hz + install_ns
        summary = dict(status="passed", setup_ticks=setup, decode_ticks=dict(totals),
                       native_pim_checks=exe.pim_reference_checks, total_device_ticks=total_ticks,
                       installed_route_cpu_ns=install_ns, total_plus_host_ms=total_ns/1e6,
                       perplexity=math.exp(total_nll/(BATCH*STEPS)), mean_nll=total_nll/(BATCH*STEPS),
                       outputs=np.stack(outputs,axis=1).tolist())
        (path/"result.json").write_text(json.dumps(summary,indent=2)+"\n")
        return summary
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    directory = args.output
    spec = SPECS["gpt2_small"]
    config = json.loads(prefix.full.BASELINE.read_text())
    weights = GPT2Weights(ROOT/config["weights_dir"])
    meta = json.loads((args.input.parent/"inputs.json").read_text())
    data = np.load(args.input)
    if (meta["status"]!="passed" or data.shape!=(BATCH,CONTEXT+STEPS) or
            digest_file(args.input)!=meta["token_file_sha256"] or data.dtype!=np.int32):
        raise ValueError("Did not receive the sealed, matched text workload")
    earlier = json.loads((KNOWN/"gpt-b16-full/inputs.json").read_text())
    tokens = data[:,CONTEXT-1:-1].copy()
    targets = data[:,CONTEXT:].copy()
    prompt = data[:,:CONTEXT-1].copy()
    if (weights.sha256!=earlier["weights_sha256"] or
            prefix.full.digest(prompt)==earlier["prompt_sha256"] or
            prefix.full.digest(tokens)==earlier["decode_input_sha256"]):
        raise ValueError("No independent input pair or checkpoint mismatch")
    directory.mkdir()
    recorded = dict(text_manifest_sha256=digest_file(args.input.parent/"inputs.json"),
                    checkpoint_sha256=weights.sha256, prompt_sha256=prefix.full.digest(prompt),
                    decode_sha256=prefix.full.digest(tokens), target_sha256=prefix.full.digest(targets),
                    library_sha256=digest_file(prefix.full.LIBRARY), hardware_sha256=digest_file(HARDWARE),
                    source_sha256=digest_file(Path(__file__)), batch=BATCH, context=CONTEXT, steps=STEPS)
    (directory/"run-config.json").write_text(json.dumps(recorded,indent=2)+"\n")

    model, initial = helper.prepare(spec,weights,prompt)
    tiers = read_profiles(KNOWN/"native-gpt")[(spec.name,BATCH,CONTEXT)]
    shape_hw = Hardware(HARDWARE)
    admission_hw = Hardware(HARDWARE)
    admission_hw.dla_model = None
    original, _ = prefix.full.paise_reference(
        tiers[1024],admission_hw,spec,BATCH,CONTEXT,1024)
    chosen = Allocation(tuple(tiers[512][op] for op in NAMES),(spec.layers,0))
    if original.counts!=(0,0) or chosen.used_rows()>shape_hw.pim["data_rows"]:
        raise ValueError("The calibrated route does not match the study or fit in PIM")
    print("TEXT_READY AS compact on every layer, AV GPU; manuscript path all GPU",flush=True)
    old = run_arm(model,initial,tokens,targets,original,directory/"manuscript-ema",config["atu_parameters"])
    candidate = run_arm(model,initial,tokens,targets,chosen,directory/"compact-as",config["atu_parameters"])
    same = int(np.count_nonzero(np.array(old["outputs"])==np.array(candidate["outputs"])))
    drift = candidate["mean_nll"]-old["mean_nll"]
    speedup = old["total_plus_host_ms"]/candidate["total_plus_host_ms"]
    summary = dict(status="passed", config=recorded, work_tokens=BATCH*STEPS, full_layers=spec.layers,
                   evidence="Pretrained full graph, native PIM, architectural GPU timing, matched offline text",
                   speedup=speedup, relative_latency_reduction=1-1/speedup, argmax_matches=same,
                   mean_nll_delta=drift, relative_perplexity_delta=math.expm1(drift),
                   original={k:v for k,v in old.items() if k!="outputs"},
                   candidate={k:v for k,v in candidate.items() if k!="outputs"})
    (directory/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()

