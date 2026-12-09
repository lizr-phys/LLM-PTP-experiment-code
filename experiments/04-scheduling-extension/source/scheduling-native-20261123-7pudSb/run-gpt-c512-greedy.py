"""Check actual autoregressive outputs on the independently timed GPT-2 anchor."""
import json
from pathlib import Path
from runpy import run_path
import sys
from time import monotonic

import numpy as np

from paise.ablation_reviewer import packed_attention
from paise.atu_streaming import streamed_input
from paise.model import KVCache, Transformer, check_decode_workload

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"exact-layer-replay"))
from packed_replay import packed_attention_simd

core=run_path(str(HERE/"run-gpt-native.py"))
(Hardware, StudyBackend, Statistics, prefix, helper, NAMES, SPECS, GPT2Weights,
 ROOT, HARDWARE, KNOWN, digest_file, read_profiles, Allocation) = (
    core[name] for name in ("Hardware","StudyBackend","Statistics","prefix","helper","NAMES","SPECS",
                            "GPT2Weights","ROOT","HARDWARE","KNOWN","digest_file","read_profiles","Allocation")
)
B,C,R=16,512,32
EOS=50256


class NumericPrefix(prefix.FrozenKVExecutor):
    """Use the verified packed arithmetic with the normal GPU tail and combine calls."""

    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.exact_checks=0

    def _pim_attention(self,name,layer,cache,operand):
        self.note(name,layer,cache.shape)
        layout=self.layouts[layer,name]
        as_op=name==NAMES["AS"]
        active_rows=cache.shape[2] if as_op else None
        columns=layout.cols if as_op else cache.shape[2]
        live=operand[:,:,0,:].reshape(layout.matrices,columns)
        physical=streamed_input(layout,live,columns)
        output=packed_attention_simd(layout,physical,active_rows)
        if layer==0 and self.token in (0,R-1):
            ref=packed_attention(layout,physical,active_rows)
            if not np.array_equal(output.view(np.uint16),ref.view(np.uint16)):
                raise ValueError("Packed AS/AV arithmetic changed at the new GPT shape")
            self.exact_checks+=1
        return output.reshape(self.batch,self.spec.heads,1,-1)


def generate(model, cache, token, plan, hardware, setup, use_prefix, out):
    backend=helper.ReconstructionBackend(hardware,ROOT)
    stats=Statistics(backend)
    cls=NumericPrefix if use_prefix else prefix.full.CapacityExecutor
    options=dict(prefix_tokens=C-1,read_only=NAMES.values()) if use_prefix else {}
    exe=cls(model.spec,hardware,backend,stats,"paise",B,C-1,"as_av",cache.capacity,
            frontend="atu_forward",output_path="active",atu_parameters=setup,
            verify_pim=False,**options)
    model.exec=exe
    start=monotonic()
    try:
        exe.load_plan(plan,cache,C)
        answers=[]
        forced_eos=0
        with out.open("x") as log:
            for step in range(R):
                if cache.length!=C-1+step:
                    raise ValueError("Autoregressive KV position advanced incorrectly")
                exe.calls.clear()
                stats.events.clear()
                exe.next_token(step,C)
                sent=token.copy()
                out_logits=model.forward(sent,cache)
                calls=[row | {"token":0} for row in exe.calls]
                check_decode_workload(calls,model.spec,1,C+step,B)
                if out_logits.shape!=(B,1,model.spec.vocab) or not np.isfinite(out_logits).all():
                    raise ValueError("Invalid model output")
                chosen=out_logits.argmax(axis=-1).astype(np.int32)
                if step+1<R and np.any(chosen==EOS):
                    forced_eos+=int(np.count_nonzero(chosen==EOS))
                    out_logits[...,EOS]=-np.inf
                    chosen=out_logits.argmax(axis=-1).astype(np.int32)
                answers.append(chosen[:,0].copy())
                log.write(json.dumps(dict(step=step,context=C+step,input=sent[:,0].tolist(),
                                          emitted=chosen[:,0].tolist()))+"\n")
                log.flush()
                token=chosen
                model.last_attention.clear()
                print(f"GREEDY {'prefix' if use_prefix else 'gpu'} {step+1}/{R} "
                      f"elapsed={monotonic()-start:.2f}s",flush=True)
        if use_prefix and (exe.split_counts!=dict.fromkeys(NAMES,R*model.spec.layers)
                           or exe.exact_checks!=4):
            raise ValueError("Not every layer and step used the qualified dual prefix")
        if not use_prefix and exe.layouts:
            raise ValueError("Baseline installed unexpected PIM data")
        return np.stack(answers,axis=1),forced_eos
    finally:
        backend.close()


def main():
    source=HERE/"gpt-c512-heldout/summary.json"
    calibration=json.loads(source.read_text())
    policy,=[r for r in calibration["coverage"] if r["output_steps"]==R]
    if (calibration["status"]!="passed" or
            tuple(policy[k] for k in ("with_budget_route","as_mode","av_mode",
                 "as_layers","av_layers","as_capacity","av_capacity"))!=("compiled","prefix","prefix",12,12,512,512)):
        raise ValueError("The available runtime plan differs from the held-out comparison")
    input_path=HERE/"gpt-text/fixed-inputs.npy"
    manifest=json.loads((input_path.parent/"inputs.json").read_text())
    corpus=np.load(input_path,allow_pickle=False)
    if (corpus.shape!=(B,C) or corpus.dtype!=np.int32 or
            digest_file(input_path)!=manifest["token_file_sha256"]):
        raise ValueError("Unexpected natural-language prompt corpus")
    spec=SPECS["gpt2_small"]
    config=json.loads(prefix.full.BASELINE.read_text())
    weights=GPT2Weights(ROOT/config["weights_dir"])
    model=Transformer(spec,weights=weights)
    hw=Hardware(HARDWARE)
    cap=C+R-1
    cache=KVCache(spec,B,cap)
    for i in range(0,C-1,32):
        model.forward(corpus[:,i:min(i+32,C-1)],cache)
        model.exec.calls.clear()
        model.last_attention.clear()
    fingerprint=prefix.full.digest(cache.k[...,:C-1,:],cache.v[...,:C-1,:])
    path=HERE/"gpt-c512-greedy"
    path.mkdir()
    prior=read_profiles(KNOWN/"native-gpt")[(spec.name,B,C)][512]
    choices=tuple(prior[op] for op in NAMES)
    both=Allocation(choices,(spec.layers,spec.layers))
    if both.used_rows()>hw.pim["data_rows"]:
        raise ValueError("Paired numerical route exceeds the physical row budget")
    a,sa=generate(model,cache,corpus[:,-1:],Allocation(choices,(0,0)),hw,config["atu_parameters"],
                  False,path/"gpu.jsonl")
    cache.k[...,C-1:,:]=0
    cache.v[...,C-1:,:]=0
    cache.length=C-1
    if fingerprint!=prefix.full.digest(cache.k[...,:C-1,:],cache.v[...,:C-1,:]):
        raise ValueError("GPU output changed the other arm's prompt cache")
    b,sb=generate(model,cache,corpus[:,-1:],both,hw,config["atu_parameters"],
                  True,path/"prefix.jsonl")
    if fingerprint!=prefix.full.digest(cache.k[...,:C-1,:],cache.v[...,:C-1,:]):
        raise ValueError("Candidate wrote to the immutable common prompt")
    equal=a==b
    first_difference=[int(np.argmax(~same))+1 if not same.all() else None for same in equal]
    report=dict(status="passed",scope="Numerical self-feeding, no candidate device timing from this run",
                model=spec.name,layers=spec.layers,batch=B,initial_context=C,steps=R,
                n_outputs_each=a.size,packed_queries=2*spec.layers*R,
                matching_generated_positions=int(equal.sum()),
                identical_whole_requests=int(equal.all(axis=1).sum()),first_difference=first_difference,
                min_new_tokens=R,eos_masking_events={"gpu":sa,"prefix":sb},
                prompt_sha256=digest_file(input_path),weights_sha256=weights.sha256,
                paired_numeric_prefix_kv_sha256=fingerprint,heldout_plan_sha256=digest_file(source),
                output_sha256={"gpu":prefix.full.digest(a),"prefix":prefix.full.digest(b)})
    with (path/"comparison.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()

