"""Dense-lambda online measurements on real PIM. Fixed-shape host work is cached."""
import csv,hashlib,json,math,time
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
def write_csv(path,rows):
    if not rows:return
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def prepare(root,out):
    """Recover only layer0 Q/prob; prove they reproduce stored canonical K/V."""
    from .model import SPECS,Transformer,KVCache,FunctionalExecutor,softmax
    from .pretrained import GPT2Weights
    import sys
    sys.path.insert(0,str(root/"tests"))
    from replay_pim_fp16 import PIMArithmeticReference
    previous=json.loads((root/"results/m1-batch-20261022/study.json").read_text())
    spec=SPECS["gpt2_small"];metadata=[];master_prompt=None;master_k=None;master_v=None
    for b in (8,4,2,1):
        source=Path(previous["cases"][str(b)]["paise"])
        cfg=json.loads((source/"config.json").read_text())["arguments"]
        result=json.loads((source/"result.json").read_text())
        if cfg["input_length"]!=128 or not previous["cases"][str(b)]["validated"]:
            raise ValueError("Unqualified source")
        data=np.load(source/"numerical.npz")
        k=np.array(data["k"][0,:,:,:128,:],copy=True);v=np.array(data["v"][0,:,:,:128,:],copy=True)
        prompt=np.array(data["prompt"],copy=True);data.close()
        if master_prompt is None:master_prompt,master_k,master_v=prompt,k,v
        else:
            if not all(np.array_equal(x,y[:b]) for x,y in ((prompt,master_prompt),(k,master_k),(v,master_v))):
                raise ValueError("Batch requests are not matched prefixes of B8")
        weights=GPT2Weights(root/cfg["weights_dir"])
        model=Transformer(spec,cfg["seed"],FunctionalExecutor(),weights=weights)
        token=prompt[:,-1:]
        embedding=weights.get("token_embedding",(spec.vocab,spec.hidden))
        pos=weights.get("position_embedding",(spec.max_sequence,spec.hidden))
        x=(embedding[token].astype(np.float32)+pos[127:128]).astype(np.float16)
        a=model.normalize(x,0,"attention")
        qkv=model.exec.linear("qkv",0,a,model.weight(0,"qkv",3*spec.hidden,spec.hidden),**model.linear_parameters(0,"qkv"))
        qkv=qkv.reshape(b,1,3,spec.heads,spec.head_dim)
        q,newk,newv=[qkv[:,:,i].transpose(0,2,1,3).copy() for i in range(3)]
        if not np.array_equal(newk.view(np.uint16),k[:,:,127:128].view(np.uint16)):
            raise ValueError("Reconstructed K differs from source")
        if not np.array_equal(newv.view(np.uint16),v[:,:,127:128].view(np.uint16)):
            raise ValueError("Reconstructed V differs from source")
        oracle=PIMArithmeticReference();oracle.phase="decode"
        scores=oracle.scores(0,k,q)
        scaled=(scores.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16)
        prob=softmax(scaled,np.ones((1,1,1,128),bool))
        expected_av=oracle.values(0,v,prob)
        p=out/f"input-b{b}.npz"
        np.savez(p,k=k,v=v,q=q,prob=prob,expected_as=scores,expected_av=expected_av,prompt=prompt)
        if b==1 and (source/"attention-inputs.npz").exists():
            old=np.load(source/"attention-inputs.npz")
            if not (np.array_equal(old["q_s128_l0"].view(np.uint16),q.view(np.uint16)) and
                    np.array_equal(old["p_s128_l0"].view(np.uint16),prob.view(np.uint16))):
                raise ValueError("Recovered Q/prob do not reproduce stored B1 capture")
            old.close()
        metadata.append({"batch":b,"source":str(source),"fixture":str(p),"fixture_sha256":sha(p),
             "source_numerical_sha256":sha(source/"numerical.npz"),"source_result_sha256":sha(source/"result.json"),
             "weights_sha256":weights.sha256,"matched_batch_prefix":True,
             "last_kv_reconstructed_bitwise":True,"source_gpu_gate":result.get("cross_mode_correctness"),
             "scope":"pretrained layer0 attention inputs reconstructed from qualified full-model source; not new generation"})
        print("INPUT_PREPARED",b,flush=True)
        del model,weights,embedding,pos,qkv
    dump(out/"inputs.json",metadata)

class PreparedBlock:
    """Caches constant shape transforms, preserving every charged time and real PIM I/O."""
    def __init__(self,root,fixture,hw,capacity=1024):
        from .model import SPECS,KVCache
        from .statistics import Statistics
        from .experiment import PaiseExecutor
        from .backend import Gem5Backend
        from .layout import Layout,ColumnSequentialLayout
        self.capacity=capacity
        if capacity<128:raise ValueError("KV capacity must cover context128")
        self.root=root;self.hw=hw;self.backend=Gem5Backend(hw,root);self.stats=Statistics(self.backend)
        data=np.load(fixture);self.k=data["k"].copy();self.v=data["v"].copy()
        self.q=data["q"].copy();self.prob=data["prob"].copy()
        self.expected={"AS":data["expected_as"].copy(),"AV":data["expected_av"].copy()};data.close()
        self.b=self.k.shape[0];s=self.k.shape[2];spec=SPECS["gpt2_small"]
        self.cache=KVCache(spec,self.b,s);self.cache.length=s-1
        self.cache.k[0,:,:,:s-1]=self.k[:,:,:s-1];self.cache.v[0,:,:,:s-1]=self.v[:,:,:s-1]
        self.ex=PaiseExecutor(spec,hw,self.backend,self.stats,"paise",self.b,s,"as_av",capacity)
        ex=self.ex
        ex.plan={l:{"attention_scores":"pim","attention_values":"pim"} if l==0 else {} for l in range(spec.layers)}
        ex.layout_types={"attention_scores":Layout,"attention_values":ColumnSequentialLayout}
        ex.layout_specs={"attention_scores":(self.b*12,capacity,64,hw.pim["channels"],4),
                         "attention_values":(self.b*12,64,capacity,hw.pim["channels"],1)}
        before=self.backend.now();ex.initialize(None,self.cache);self.init_ticks=self.backend.now()-before
        self.updates=[]
        for op,values,kind in (("attention_scores",self.k[:,:,127,:].reshape(-1,64),"k"),
                                ("attention_values",self.v[:,:,127,:].reshape(-1,64),"v")):
            lay=ex.layouts[(0,op)];words,masks,payload,prep,merge=ex.dla_update(lay,127,values,kind)
            self.updates.append((op,words,masks,payload,prep,merge,values.nbytes))
        self.ops={}
        for label,op,query,rows in (
             ("AS","attention_scores",self.q[:,:,0,:].reshape(-1,64),128),
             ("AV","attention_values",np.pad(self.prob[:,:,0,:].reshape(-1,128),((0,0),(0,capacity-128))),None)):
            lay=ex.layouts[(0,op)]
            direct=lay.inputs(query)
            traced=ex.dla_inputs(lay,query,128 if label=="AV" else None)
            if not np.array_equal(direct.view(np.uint16),traced.view(np.uint16)):
                raise ValueError("Cached input differs from original DLA numerical transform")
            source_bytes=self.prob.nbytes if label=="AV" else self.q.nbytes
            inp=ex.estimate_transform(lay,source_bytes,"input")
            output=ex.estimate_transform(lay,0,"output",rows)
            self.ops[label]=(op,lay,direct,inp,output,rows)
        self.canonical=hw.cost(self.k[:,:,127:128].nbytes+self.v[:,:,127:128].nbytes,
                    self.k[:,:,127:128].nbytes+self.v[:,:,127:128].nbytes,
                    self.k[:,:,127:128].size+self.v[:,:,127:128].size,
                    math.ceil((self.k[:,:,127:128].size+self.v[:,:,127:128].size)/256))
        self.original_cost_checks=0

    def step(self,index,phase):
        ex=self.ex;hw=self.hw;backend=self.backend;ex.set_phase("decode",index)
        self.stats.events.clear()
        start=backend.now();self.stats.gpu("kv.canonical","kv_update",0,self.canonical)
        for op,words,masks,payload,prep,merge,logical in self.updates:
            self.stats.gpu("kv.index","dla",0,prep)
            partial=sum(m!=65535 for m in masks)
            ex.io_event("kv.update","transfer",0,
                lambda op=op,words=words,masks=masks,payload=payload,merge=merge:
                    backend.update("0."+op,words,masks,payload,merge.upper_ticks),
                fields={"write_bytes":len(words)*32,"rmw_read_bytes":partial*32,
                        "logical_new_bytes":logical},kind="update")
        kv_ticks=backend.now()-start;rows=[]
        for label,(op,lay,inputs,inp,output,active_rows) in self.ops.items():
            begin=backend.now();self.stats.events.clear()
            self.stats.gpu(label+".input","dla",0,inp)
            raw,cycles=ex.io_event(label,"pim_compute",0,
                lambda op=op,inputs=inputs:backend.run("0."+op,inputs),
                fields={"input_upload_bytes":inputs.nbytes,"result_transfer_bytes":lay.physical_rows*32})
            self.stats.gpu(label+".output","dla",0,output)
            got=lay.reduce(raw,active_rows).reshape(self.expected[label].shape)
            if not np.array_equal(got.view(np.uint16),self.expected[label].view(np.uint16)):
                raise ValueError("Actual PIM differs from independent FP16 reference")
            if index==0:
                traced=ex.dla_reduce(lay,raw,active_rows).reshape(got.shape)
                if not np.array_equal(traced.view(np.uint16),got.view(np.uint16)):
                    raise ValueError("Cached reduction differs from original DLA")
                self.original_cost_checks+=1
            duration=backend.now()-begin
            if sum(e["duration_ticks"] for e in self.stats.events)!=duration:
                raise ValueError("Invalid exclusive timeline sum")
            service=sum(e["duration_ticks"] for e in self.stats.events if e["category"] in ("pim_compute","transfer","sync"))
            rows.append({"operator":label,"phase":phase,"step":index,"pim_service_ticks":service,
                "kernel_ticks":sum(e["duration_ticks"] for e in self.stats.events if e["category"]=="pim_compute"),
                "operator_ticks":duration,"kv_update_ticks":kv_ticks,"numerical_bitwise_passed":True})
        return rows

def run(argv):
    import argparse
    from .hardware import Hardware
    from .r2c2_feedback import EMAFeedback
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--input",required=True)
    p.add_argument("--output",required=True);p.add_argument("--lambda-value",type=float,required=True)
    p.add_argument("--warmup",type=int,default=8);p.add_argument("--reference",type=int,default=128)
    p.add_argument("--samples",type=int,default=128);p.add_argument("--window",type=int,default=8)
    p.add_argument("--kv-capacity",type=int,default=1024)
    p.add_argument("--calibration")
    p.add_argument("--protocol",choices=("prepared","original"),default="prepared")
    a=p.parse_args(argv);root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    hw=Hardware(root/"configs/hardware/gpu_trace_512.json");wall=time.monotonic()
    block=PreparedBlock(root,Path(a.input),hw,a.kv_capacity);allrows=[];refs={"AS":[],"AV":[]};feedback=None;pred={}
    calibration=None
    if a.calibration:
        calibration=json.loads(Path(a.calibration).read_text())
        if a.reference!=0 or calibration["batch"]!=block.b or calibration["kv_capacity"]!=a.kv_capacity:
            raise ValueError("Calibration incompatible with batch/capacity or reference phase")
        if calibration["input_sha256"]!=sha(a.input) or calibration["tick_hz"]!=hw.tick_hz:
            raise ValueError("Calibration incompatible with input/clock")
        if calibration["reference"]<64 or calibration["status"]!="passed":
            raise ValueError("Calibration is not a qualified complete reference run")
    f=out/"samples.csv"
    for index in range(a.warmup+a.reference+a.samples):
        phase="warmup" if index<a.warmup else "reference" if index<a.warmup+a.reference else "sample"
        if phase=="sample" and feedback is None:
            pred={op:(calibration["reference_means_ticks"][op] if calibration else float(np.mean(values)))/1.5 for op,values in refs.items()}
            feedback={op:EMAFeedback(a.lambda_value,a.window) for op in refs}
        if a.protocol=="original":
            ex=block.ex;ex.set_phase("decode",index)
            ex.kv_update(0,block.k[:,:,127:128],block.v[:,:,127:128],127,block.cache)
            rows=[]
            for op,fn in (("AS",lambda:ex.scores(0,block.k,block.q)),
                          ("AV",lambda:ex.values(0,block.v,block.prob))):
                before=block.backend.now();first=len(block.stats.events);got=fn();ev=block.stats.events[first:]
                if not np.array_equal(got.view(np.uint16),block.expected[op].view(np.uint16)):
                    raise ValueError("Original protocol reference mismatch")
                rows.append({"operator":op,"phase":phase,"step":index,
                  "pim_service_ticks":sum(e["duration_ticks"] for e in ev if e["category"] in ("pim_compute","transfer","sync")),
                  "kernel_ticks":sum(e["duration_ticks"] for e in ev if e["category"]=="pim_compute"),
                  "operator_ticks":block.backend.now()-before,"kv_update_ticks":0,"numerical_bitwise_passed":True})
        else:rows=block.step(index,phase)
        for row in rows:
            op=row["operator"]
            if phase=="reference":refs[op].append(row["pim_service_ticks"])
            eta=feedback[op].observe(row["pim_service_ticks"],pred[op]) if phase=="sample" else None
            row.update(batch=block.b,context=128,lambda_value=a.lambda_value,window=a.window,
                       observation=index-a.warmup-a.reference+1 if phase=="sample" else None,
                       update=feedback[op].updates if phase=="sample" else None,eta=eta,
                       predicted_ticks=pred.get(op),reference_target=1.5,tick_hz=hw.tick_hz)
            allrows.append(row)
        if index%16==0:
            write_csv(f,allrows)
            print("GRID_PROGRESS",block.b,a.lambda_value,phase,index,round(time.monotonic()-wall,2),flush=True)
    write_csv(f,allrows)
    dump(out/"result.json",{"status":"passed","batch":block.b,"lambda":a.lambda_value,"window":a.window,
         "warmup":a.warmup,"reference":a.reference,"samples":a.samples,"kv_capacity":a.kv_capacity,
         "reference_means_ticks":{op:float(np.mean(values)) if values else calibration["reference_means_ticks"][op] for op,values in refs.items()},
         "calibration":{"path":a.calibration,"sha256":sha(a.calibration)} if a.calibration else None,
         "independent_bitwise_checks":len(allrows),"input_sha256":sha(a.input),
         "tick_hz":hw.tick_hz,"pim_cycle_ticks":hw.pim["cycle_ticks"],
         "initialization_ticks_excluded":block.init_ticks,"wall_seconds":time.monotonic()-wall,
         "prediction_bias_controlled":True,"target_ratio":1.5,"online_update_after_each_actual_execution":True,
         "fresh_simulator_process":True,"protocol":a.protocol,
         "prepared_input_and_reduce_equivalence_checks":block.original_cost_checks,
         "cost_model":"unchanged GPU/DLA costs plus actual PIM; host-only repeated deterministic transforms cached",
         "scope":f"fixed one-layer attention repeated at context128/KV{a.kv_capacity}; not autoregressive generation or complete LLM-PTP"})
    block.backend.dump_stats()
