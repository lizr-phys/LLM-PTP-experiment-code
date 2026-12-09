#!/usr/bin/env python3
"""Export a full Llama FP16 PIM-arithmetic trajectory; no simulated PIM timing."""
import argparse,csv,json,sys,time,hashlib,dataclasses
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests")]
from paise.model import Transformer,KVCache,SPECS
from paise.attention_capture import AttentionCapture
from paise.motivation import read_json,dump_json,sha
from replay_pim_fp16 import PIMArithmeticReference
EXCLUDE={"attention_scores","attention_values","attention_scale","softmax"}
class CaptureReference(PIMArithmeticReference):
 def __init__(self,contexts):
  super().__init__();self.capture=AttentionCapture(contexts)
 def scores(self,layer,k,q):
  self.capture.scores(layer,k,q,self.phase)
  if self.phase=="decode":self.note("attention_scores",layer,k.shape,arithmetic="independent_PIM_FP16")
  return super().scores(layer,k,q)
 def values(self,layer,v,p):
  self.capture.values(layer,v,p,self.phase)
  if self.phase=="decode":self.note("attention_values",layer,v.shape,arithmetic="independent_PIM_FP16")
  return super().values(layer,v,p)
def gpu_rows(path):
 with (path/"operators.csv").open() as f:
  reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
 keep=[x for x in rows if x["phase"]=="decode" and
       (x["category"]=="gpu_compute" and x["name"] not in EXCLUDE or x["name"]=="kv.canonical")]
 return fields,keep
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument("--donor",required=True);p.add_argument("--validate-physical")
 p.add_argument("--output-dir",required=True);a=p.parse_args()
 if sys.platform!="linux":p.error("Ubuntu only")
 donor=(ROOT/a.donor).resolve();out=(ROOT/a.output_dir).resolve()
 if not donor.is_relative_to(ROOT) or not out.is_relative_to(ROOT):p.error("Stay inside PAISE")
 out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
 cfg=read_json(donor/"config.json");args=cfg["arguments"]
 if (args["model"],args["input_length"],args["output_length"],args["pim_kv_capacity"],args["seed"])!=("llama2_7b",128,4,1024,7):
  raise ValueError("Donor differs from selected Llama controls")
 versions=read_json(donor/"versions.json")
 core=["model.py","experiment.py","layout.py","dla_trace.py","backend.py","attention_capture.py","statistics.py","pretrained.py"]
 matches={n:versions["inputs"].get("src/paise/"+n)==sha(ROOT/"src/paise"/n) for n in core}
 if not all(matches.values()):raise ValueError("Donor functional/timing implementation differs")
 actual=np.load(donor/"numerical.npz",allow_pickle=False);prompt=actual["prompt"].copy()
 spec=SPECS["llama2_7b"];batch=args["batch_size"];contexts=[128,129,130,131]
 physical=(ROOT/a.validate_physical).resolve() if a.validate_physical else None
 target=np.load(physical/"numerical.npz",allow_pickle=False) if physical else None
 if target is not None and not np.array_equal(prompt,target["prompt"]):raise ValueError("Calibration prompts differ")
 fields,rows=gpu_rows(donor);interval_proof=dict(donor=str(donor),rows=len(rows),physical_comparison_available=physical is not None)
 if physical:
  fields2,rows2=gpu_rows(physical)
  signature=lambda values:[tuple(x[k] for k in ["token","layer","name","category","duration_ticks"]) for x in values]
  equal=signature(rows)==signature(rows2);interval_proof["gpu_other_intervals_bitwise_equal"]=equal
  if not equal:raise ValueError("GPU-only timing donor differs from PAISE non-attention intervals")
 dump_json(out/"gpu-interval-proof.json",interval_proof)
 ex=CaptureReference(contexts);model=Transformer(spec,7,ex)
 cache=KVCache(spec,batch,131)
 model.forward(prompt[:,:-1],cache)
 ex.phase="decode";token=prompt[:,-1:];logits=[];hidden=[];tokens=[];checks=[]
 for step in range(4):
  ex.token=step
  value=model.forward(token,cache)[:,-1,:];last=model.last_hidden[:,0,:].copy()
  token=np.argmax(value,axis=-1).astype(np.int64)[:,None]
  logits.append(value.copy());hidden.append(last);tokens.append(token[:,0].copy())
  check=dict(token=step,cache_length=cache.length)
  if target is not None:
   check.update(logits_bitwise_equal=bool(np.array_equal(value.view(np.uint16),target["logits"][step].view(np.uint16))),
     hidden_bitwise_equal=bool(np.array_equal(last.view(np.uint16),target["hidden"][step].view(np.uint16))),
     tokens_equal=bool(np.array_equal(token[:,0],target["tokens"][step])))
   if not all(check[k] for k in ["logits_bitwise_equal","hidden_bitwise_equal","tokens_equal"]):
    dump_json(out/"calibration-failure.json",dict(check=check,physical=str(physical)))
    raise ValueError("Offline trajectory differs from actual physical PAISE source")
  checks.append(check);print("OFFLINE_FP16_TOKEN",batch,check,flush=True)
 cache_equal=None
 if target is not None:
  cache_equal={key:bool(np.array_equal(getattr(cache,key).view(np.uint16),target[key].view(np.uint16))) for key in ["k","v"]}
  if not all(cache_equal.values()):raise ValueError("Offline canonical KV differs from actual physical source")
 np.savez(out/"numerical.npz",prompt=prompt,logits=np.stack(logits),hidden=np.stack(hidden),tokens=np.stack(tokens),k=cache.k,v=cache.v)
 ex.capture.save(out,spec)
 with (out/"operators.csv").open("w",newline="") as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 dump_json(out/"workload_calls.json",ex.calls)
 copied=dict(cfg);copied["arguments"]={**args,"mode":"offline_pim_fp16_input","offload_policy":"as_av","capture_contexts":"128,129,130,131"}
 copied["source_kind"]="offline_exact_PIM_FP16_transformer_with_GPU_interval_donor"
 copied["physical_PIM_timing_available"]=False
 dump_json(out/"config.json",copied)
 provenance=dict(status="matched_physical_full_model" if physical else "generated_pending_measured_PIM_validation",
    source_kind=copied["source_kind"],physical_full_model_executed=False,checks=checks,cache_equal=cache_equal,
    donor=str(donor),physical_calibration=str(physical) if physical else None,
    donor_numerical_sha256=sha(donor/"numerical.npz"),core_matches=matches,
    all_prompts_distinct=len({hashlib.sha256(x.tobytes()).hexdigest() for x in prompt})==batch,
    nonzero_k_by_request=[int(np.count_nonzero(cache.k[:,b])) for b in range(batch)],
    nonzero_v_by_request=[int(np.count_nonzero(cache.v[:,b])) for b in range(batch)],
    wall_seconds=time.monotonic()-start,scope="Actual full32-layer numeric Transformer execution; no timing or relaxed GPU gate")
 dump_json(out/"calibration.json",provenance)
 dump_json(out/"result.json",dict(status="source_generated",model=dataclasses.asdict(spec),hardware=cfg["hardware"],
    batch=batch,input_length=128,output_length=4,pim_kv_capacity=1024,seed=7,
    precision="FP16 storage; GPU FP32 accumulate; PIM FP16 lane accumulate",
    data_kind="deterministic_untrained_full_shape",source_kind=copied["source_kind"],
    physical_full_model_executed=False,attention_capture="attention-capture.json",timing_provenance=interval_proof,
    numerical_validation=provenance["status"],not_device_performance_result=True))
 dump_json(out/"versions.json",dict(source_sha256={str(f.relative_to(ROOT)):sha(f) for f in [Path(__file__),ROOT/"src/paise/model.py",ROOT/"tests/replay_pim_fp16.py",ROOT/"src/paise/attention_capture.py"]},
    donor_versions_sha256=sha(donor/"versions.json"),gem5_sha256=versions["gem5_sha256"],source_executed_gem5=False))
 print("OFFLINE_SOURCE",out,provenance["status"],flush=True)
if __name__=="__main__":main()
