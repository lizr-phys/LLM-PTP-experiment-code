#!/usr/bin/env python3
"""Shared Ubuntu workload runner: preserve runs and block unvalidated integration."""
import argparse,datetime,hashlib,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_logged import git_state,sha256,capture

def main(label_prefix="m1"):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["gpt2_small","llama2_7b"],default="gpt2_small")
    p.add_argument("--input-length",type=int,default=3);p.add_argument("--output-length",type=int,default=1)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--hardware",default="configs/hardware/baseline.json")
    p.add_argument("--mode",choices=["gpu_only","paise","ideal"],default="gpu_only")
    p.add_argument("--weights-dir",help="Verified GPT2 checkpoint directory inside PAISE")
    p.add_argument("--prompt-ids",help="JSON token IDs [batch,input_length] inside PAISE")
    p.add_argument("--capture-contexts",help="Comma-separated causal attention checkpoints; also records decode steps")
    p.add_argument("--offload-policy",choices=["auto","as_only","as_av"],default="auto")
    p.add_argument("--pim-kv-capacity",type=int,help="Explicit PIM KV reservation; default=model max sequence")
    p.add_argument("--seed",type=int,default=7);p.add_argument("--output-dir",default="results/m1")
    group=p.add_mutually_exclusive_group();group.add_argument("--smoke",action="store_true")
    group.add_argument("--formal",action="store_true")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--allow-long",action="store_true",help="operator explicitly authorized long simulation")
    p.add_argument("--timeout",type=int,default=180)
    a=p.parse_args()
    if sys.platform!="linux":p.error("All builds, numerical tests, simulations and experiments run on Ubuntu")
    spec=json.loads((ROOT/f"configs/models/{a.model}.json").read_text())["model"]
    hw=(ROOT/a.hardware).resolve()
    if not hw.is_relative_to(ROOT):p.error("Use a versioned hardware file inside PAISE")
    hardware=json.loads(hw.read_text())
    if min(a.input_length,a.output_length,a.batch_size)<=0:p.error("Lengths/batch must be positive")
    if a.input_length+a.output_length-1>spec["max_sequence"]:p.error("Sequence exceeds model position limit")
    if a.mode=="gpu_only" and a.offload_policy!="auto":p.error("GPU-only has no offload policy")
    capacity=spec["max_sequence"] if a.pim_kv_capacity is None else a.pim_kv_capacity
    if not a.input_length+a.output_length-1<=capacity<=spec["max_sequence"]:
        p.error("PIM KV capacity must cover all tokens and stay within the model limit")
    if a.mode!="gpu_only" and a.offload_policy=="auto" and capacity!=spec["max_sequence"]:
        p.error("Automatic paper scheduling requires full model KV capacity; use explicit AS arms for a bounded reservation")
    if a.smoke and (a.output_length>4 or a.batch_size>1 or a.input_length>32):
        p.error("Smoke: full model geometry, input<=32/output<=4/batch=1")
    d,h,ff=spec["layers"],spec["hidden"],spec["intermediate"]
    estimate=dict(model=spec,decode_steps=a.output_length,
        per_token_qkv_calls=d,per_token_attention_scores_calls=d,
        per_token_attention_values_calls=d,per_token_kv_updates=d,
        final_cache_length=a.input_length+a.output_length-1,pim_kv_capacity=capacity,
        canonical_kv_bytes=2*d*a.batch_size*(a.input_length+a.output_length-1)*h*2,
        requested_placement=("cost_model" if a.offload_policy=="auto" else
                             ["attention_scores"] if a.offload_policy=="as_only" else
                             ["attention_scores","attention_values"]),
        note="Plan only has no simulated cycles, output correctness or performance result")
    if a.plan_only:
        print(json.dumps(dict(status="plan_only",arguments=vars(a),estimate=estimate,
                              hardware=hardware),indent=2));return 0
    evidence=ROOT/"reports/integration-current.json"
    if not evidence.exists() or not json.loads(evidence.read_text()).get("integrated_nonzero_gemv_passed"):
        p.error("Integrated nonzero guest GEMV gate is not satisfied; inspect reports/integration-current.json")
    verified=json.loads(evidence.read_text())
    if not verified.get("resident_nonuniform_gemv_passed"):
        p.error("Nonuniform resident-tensor gate missing; run scripts/validate_integration.py")
    for path,expected in verified.get("bridge_sha256",{}).items():
        if sha256(ROOT/path)!=expected:p.error("Bridge source changed after validation: "+path)
    if (a.formal or a.model=="llama2_7b" or a.mode!="gpu_only") and not a.allow_long:
        p.error("This run includes large profiling/residency or a formal workload. Obtain confirmation and use --allow-long")
    exe=ROOT/"vendor/gem5-pim/build/X86/gem5.opt"
    if not exe.exists():p.error("gem5.opt is absent; build first")
    if sha256(exe)!=verified.get("gem5_sha256"):p.error("gem5 binary changed after integration verification")
    parent=(ROOT/a.output_dir).resolve()
    if not parent.is_relative_to(ROOT):p.error("Output must remain inside PAISE")
    weights=(ROOT/a.weights_dir).resolve() if a.weights_dir else None
    prompt_ids=(ROOT/a.prompt_ids).resolve() if a.prompt_ids else None
    if weights and (not weights.is_relative_to(ROOT) or not (weights/"model.safetensors").exists()):
        p.error("Verified checkpoint must exist inside PAISE")
    if weights and a.model!="gpt2_small":p.error("Pretrained loader currently supports GPT2-small")
    if prompt_ids and (not prompt_ids.is_relative_to(ROOT) or not prompt_ids.is_file()):
        p.error("Prompt JSON must exist inside PAISE")
    weight_info=None if weights is None else dict(directory=str(weights.relative_to(ROOT)),
        sha256=sha256(weights/"model.safetensors"))
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%dT%H%M%S%f")
    suffix="" if a.offload_policy=="auto" else "-"+a.offload_policy
    out=parent/f"{stamp}-{a.model}-{a.mode}-{hardware['name']}{suffix}"
    out.mkdir(parents=True,exist_ok=False)
    config=dict(arguments=vars(a),estimate=estimate,hardware=hardware,
                hardware_sha256=sha256(hw),model_sha256=sha256(ROOT/f"configs/models/{a.model}.json"),
                data_kind="pretrained_gpt2_fp16" if weights else "deterministic_untrained_full_shape",
                weights=weight_info)
    (out/"config.json").write_text(json.dumps(config,indent=2))
    cmd=[str(exe),"--outdir="+str(out/"m5out"),str(ROOT/"configs/gem5/m1.py"),
         "--root-dir",str(ROOT),"--model",a.model,"--hardware",str(hw),"--mode",a.mode,
         "--input-length",str(a.input_length),"--output-length",str(a.output_length),
         "--batch-size",str(a.batch_size),"--seed",str(a.seed),"--output-dir",str(out),
         "--offload-policy",a.offload_policy]
    if a.pim_kv_capacity is not None:cmd+=["--pim-kv-capacity",str(a.pim_kv_capacity)]
    if weights:cmd+=["--weights-dir",str(weights)]
    if prompt_ids:cmd+=["--prompt-ids",str(prompt_ids)]
    if a.capture_contexts:cmd+=["--capture-contexts",a.capture_contexts]
    meta=dict(argv=cmd,weights=weight_info,prompt_sha256=sha256(prompt_ids) if prompt_ids else None,git=[git_state(ROOT/p) for p in
        (".","vendor/gem5-pim","vendor/gem5-pim/ext/pimsim/PIMSimulator")],
        gem5_sha256=sha256(exe),inputs={
            str(p.relative_to(ROOT)):sha256(p)
            for folder in ("src","scripts","configs","tests")
            for p in (ROOT/folder).rglob("*")
            if p.is_file() and p.suffix in (".py",".c",".cpp",".h",".hh",".json",".ini")})
    (out/"versions.json").write_text(json.dumps(meta,indent=2))
    # The bounded logger owns process termination and preserves source patches.
    label=f"{label_prefix}-{a.model}-{a.mode}-{hardware['name']}{suffix}"
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1")
    logged=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label",label,
            "--timeout",str(a.timeout),"--seed",str(a.seed),"--config",str(out/"config.json"),"--",*cmd]
    with (out/"runner.log").open("w") as log:
        proc=subprocess.run(logged,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    result=json.loads((out/"result.json").read_text()) if (out/"result.json").exists() else None
    (out/"execution.json").write_text(json.dumps(dict(exit_code=proc.returncode,
        completed=proc.returncode==0 and result is not None,output_directory=str(out)),indent=2))
    print(label_prefix.upper()+"_OUTPUT_DIRECTORY="+str(out))
    print(label_prefix.upper()+"_EXIT_CODE="+str(proc.returncode))
    return proc.returncode
if __name__=="__main__":raise SystemExit(main())
