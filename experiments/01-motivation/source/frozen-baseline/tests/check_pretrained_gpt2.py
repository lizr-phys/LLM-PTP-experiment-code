"""Pretrained GPT2 cached/full-context numerical check; no device-time claim."""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from paise.pretrained import GPT2Weights,GPT2Tokenizer
from paise.model import SPECS,Transformer,KVCache
from gpt2_independent_reference import full_reference
p=argparse.ArgumentParser()
p.add_argument("--weights-dir",required=True)
p.add_argument("--output-dir",required=True)
p.add_argument("--prompt",default="Hello world!")
p.add_argument("--output-length",type=int,default=2)
a=p.parse_args();out=(ROOT/a.output_dir).resolve()
if not out.is_relative_to(ROOT) or a.output_length<=0:p.error("Invalid output or length")
out.mkdir(parents=True,exist_ok=False)
weights=GPT2Weights(ROOT/a.weights_dir)
tokenizer=GPT2Tokenizer(ROOT/a.weights_dir)
assert tokenizer.encode("Hello world")==[15496,995]
assert tokenizer.encode("Hello world!")==[15496,995,0]
for text in ["I'm a language model.","  hello\n world\t","\u4e2d\u6587\u4e0e café 🙂","line\n\n end","trailing  "]:
    assert tokenizer.decode(tokenizer.encode(text))==text
spec=SPECS["gpt2_small"];weights.validate_spec(spec)
assert weights.file.get(weights.prefix+"h.0.attn.c_attn.weight").shape==(768,2304)
assert weights.get("0.qkv",(2304,768))[0,1]==np.float16(weights.file.get(weights.prefix+"h.0.attn.c_attn.weight")[1,0])
assert np.count_nonzero(weights.bias(0,"qkv"))>0
normw,normb=weights.norm(0,"attention")
assert not np.all(normw==1) and np.count_nonzero(normb)>0
ids=tokenizer.encode(a.prompt)
if not ids or len(ids)+a.output_length-1>spec.max_sequence:p.error("Invalid prompt length")
(out/"prompt-ids.json").write_text(json.dumps([ids])+"\n")
model=Transformer(spec,weights=weights);full=Transformer(spec,weights=weights)
cache=KVCache(spec,1,len(ids)+a.output_length-1)
if len(ids)>1:model.forward(np.array([ids[:-1]],np.int64),cache)
token=np.array([[ids[-1]]],np.int64);history=ids.copy();generated=[];checks=[];logits_all=[]
for step in range(a.output_length):
    got=model.forward(token,cache)[:,-1]
    independent=full_reference(np.array([history],np.int64),weights)
    exact=independent["logits"][:,-1]
    diff=got.astype(np.float32)-exact.astype(np.float32)
    absolute=float(np.max(np.abs(diff)))
    relative=float(np.linalg.norm(diff)/max(np.linalg.norm(exact.astype(np.float32)),1e-12))
    gt=int(got.argmax());reference_token=int(exact.argmax())
    assert np.isfinite(got).all() and gt==reference_token and absolute<=.25 and relative<=.02,(absolute,relative,gt,reference_token)
    kerror=float(np.max(np.abs(cache.k[...,:cache.length,:].astype(np.float32)-independent["k"].astype(np.float32))))
    verror=float(np.max(np.abs(cache.v[...,:cache.length,:].astype(np.float32)-independent["v"].astype(np.float32))))
    assert max(kerror,verror)<=.25,(kerror,verror)
    checks.append(dict(step=step,max_abs_error=absolute,relative_l2=relative,next_token_equal=gt==reference_token,k_max_abs_error=kerror,v_max_abs_error=verror))
    generated.append(gt);logits_all.append(got.copy());history.append(gt);token=np.array([[gt]],np.int64)
    print("PRETRAINED_TOKEN",step,gt,"errors",absolute,relative,flush=True)
np.savez(out/"numerical.npz",prompt=np.array([ids]),tokens=np.array(generated)[:,None],
         logits=np.stack(logits_all),k=cache.k[...,:cache.length,:],v=cache.v[...,:cache.length,:])
result=dict(passed=True,scope="cached implementation versus independent NumPy Conv1D reference; no external framework or hardware timing validation",
            weights_sha256=weights.sha256,model=spec.as_dict(),prompt=a.prompt,prompt_ids=ids,
            generated_ids=generated,decoded=tokenizer.decode(history),checks=checks,
            bias_and_affine_norms_used=True,pretrained=True,external_framework_matched=False,independent_implementation_matched=True)
(out/"reference-result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
print("PRETRAINED_REFERENCE",json.dumps(result,ensure_ascii=False),flush=True)
