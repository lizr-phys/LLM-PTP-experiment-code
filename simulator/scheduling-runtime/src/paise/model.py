"""Complete deterministic Transformer reference; these are NOT pretrained weights."""
from collections import OrderedDict
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden: int
    heads: int
    intermediate: int
    vocab: int
    max_sequence: int
    architecture: str
    @property
    def head_dim(self):
        return self.hidden // self.heads
    def as_dict(self):
        return asdict(self) | {"head_dim": self.head_dim}

SPECS = {
    p.stem: ModelSpec(**json.loads(p.read_text())["model"])
    for p in (Path(__file__).resolve().parents[2]/"configs/models").glob("*.json")
}

class Weights:
    """Seed each tensor independently; eviction/regeneration preserves its bits."""
    def __init__(self, seed, cache_bytes=400_000_000, method="normal"):
        if method not in ("normal","quantile16"):raise ValueError("Unknown synthetic weight generator")
        self.method=method
        self.quantile_tables={}
        self.seed=seed
        self.limit=cache_bytes
        self.cache=OrderedDict()
        self.bytes=0
        self.generated_shapes={}
    def get(self, name, shape, scale=0.02):
        key=(name,tuple(shape),scale)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        digest=hashlib.sha256(f"{self.seed}:{name}:{tuple(shape)}".encode()).digest()
        rng=np.random.default_rng(int.from_bytes(digest[:8],"little"))
        if self.method=="quantile16":
            # Host-only discrete Gaussian generation: a fixed 65536-quantile
            # table maps independently seeded random indices to FP16 values.
            # Every full matrix is materialized; no tensor tiling or sparsity.
            if scale not in self.quantile_tables:
                from statistics import NormalDist
                inverse=NormalDist().inv_cdf
                quantiles=np.fromiter((inverse((i+.5)/65536) for i in range(65536)),
                                      dtype=np.float32,count=65536)
                self.quantile_tables[scale]=(quantiles*scale).astype(np.float16)
            indices=rng.integers(0,65536,size=shape,dtype=np.uint16)
            value=self.quantile_tables[scale][indices]
        else:
            value=(rng.standard_normal(shape,dtype=np.float32)*scale).astype(np.float16)
        self.generated_shapes[name]=list(shape)
        while self.cache and self.bytes+value.nbytes>self.limit:
            _,old=self.cache.popitem(last=False)
            self.bytes-=old.nbytes
        if value.nbytes<=self.limit:
            self.cache[key]=value
            self.bytes+=value.nbytes
        return value

class KVCache:
    """Canonical logical layout [layer,batch,head,position,head_dim]."""
    def __init__(self, spec, batch, capacity):
        if capacity>spec.max_sequence or capacity<=0:
            raise ValueError("KV capacity exceeds model positional limit")
        shape=(spec.layers,batch,spec.heads,capacity,spec.head_dim)
        self.k=np.zeros(shape,np.float16)
        self.v=np.zeros(shape,np.float16)
        self.length=0
        self.capacity=capacity
    def write(self, layer, k, v, start):
        # k/v shape [batch,head,new_tokens,head_dim].
        end=start+k.shape[2]
        if end>self.capacity: raise ValueError("KV overflow")
        self.k[layer,:,:,start:end,:]=k
        self.v[layer,:,:,start:end,:]=v
        return self.k[layer,:,:,:end,:],self.v[layer,:,:,:end,:]

class FunctionalExecutor:
    """FP16 storage/outputs, FP32 GPU accumulation; hooks can replace GEMV."""
    def __init__(self):
        self.calls=[]
        self.phase="prefill"
        self.token=-1
    def note(self,name,layer,shape,**extra):
        self.calls.append(dict(name=name,layer=layer,shape=list(shape),
                               phase=self.phase,token=self.token,**extra))
    def linear(self,name,layer,x,w,bias=None):
        self.note(name,layer,x.shape,weight_shape=list(w.shape))
        result=np.matmul(x.astype(np.float32),w.astype(np.float32).T)
        if bias is not None:result+=bias.astype(np.float32)
        return result.astype(np.float16)
    def scores(self,layer,k,q):
        self.note("attention_scores",layer,k.shape)
        return np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),
                         q.astype(np.float32),optimize=True).astype(np.float16)
    def values(self,layer,v,prob):
        self.note("attention_values",layer,v.shape)
        return np.einsum("bhts,bhsd->bhtd",prob.astype(np.float32),
                         v.astype(np.float32),optimize=True).astype(np.float16)
    def kv_update(self,layer,k,v,start,cache):
        self.note("kv_update",layer,k.shape,start=start,read_bytes=k.nbytes+v.nbytes,
                  write_bytes=k.nbytes+v.nbytes)
    def gpu_op(self,name,layer,x,**extra):
        self.note(name,layer,x.shape,**extra)

def layer_norm(x, eps=1e-5):
    xf=x.astype(np.float32)
    mean=np.mean(xf,axis=-1,keepdims=True)
    var=np.mean((xf-mean)**2,axis=-1,keepdims=True)
    return ((xf-mean)/np.sqrt(var+eps)).astype(np.float16)

def rms_norm(x,eps=1e-6):
    xf=x.astype(np.float32)
    return (xf/np.sqrt(np.mean(xf*xf,axis=-1,keepdims=True)+eps)).astype(np.float16)

def softmax(x,mask):
    z=x.astype(np.float32)
    z=np.where(mask,z,-np.inf)
    z=z-np.max(z,axis=-1,keepdims=True)
    exp=np.exp(z)
    return (exp/np.sum(exp,axis=-1,keepdims=True)).astype(np.float16)

def gelu(x):
    f=x.astype(np.float32)
    return (0.5*f*(1+np.tanh(np.sqrt(2/np.pi)*(f+0.044715*f**3)))).astype(np.float16)

class Transformer:
    def __init__(self,spec,seed=0,executor=None,cache_bytes=400_000_000,weights=None):
        self.spec=spec
        self.weights=Weights(seed,cache_bytes,method="quantile16" if spec.architecture=="llama" else "normal") if weights is None else weights
        if weights is not None:weights.validate_spec(spec)
        self.norm_parameter_bytes=0
        self.exec=executor or FunctionalExecutor()
        self.last_hidden=None
        self.last_attention={}
    def weight(self,layer,name,rows,cols):
        scale=0.02
        if name in ("projection","ffn_down"):
            scale/=np.sqrt(2*self.spec.layers)
        return self.weights.get(f"{layer}.{name}",(rows,cols),scale)
    def linear_parameters(self,layer,name):
        if getattr(self.weights,"pretrained",False):
            return {"bias":self.weights.bias(layer,name)}
        return {}
    def normalize(self,x,layer,kind):
        self.norm_parameter_bytes=0
        if not getattr(self.weights,"pretrained",False):
            if self.spec.architecture=="llama":
                # Standard untrained RMSNorm scale is one; it is still read.
                self.norm_parameter_bytes=self.spec.hidden*2
                self.weights.generated_shapes[f"{layer}.norm_{kind}"]=[self.spec.hidden]
            return (layer_norm if self.spec.architecture=="gpt2" else rms_norm)(x)
        weight,bias=self.weights.norm(layer,kind)
        xf=x.astype(np.float32);mean=xf.mean(axis=-1,keepdims=True)
        variance=((xf-mean)**2).mean(axis=-1,keepdims=True)
        self.norm_parameter_bytes=weight.nbytes+bias.nbytes
        return ((xf-mean)/np.sqrt(variance+1e-5)*weight.astype(np.float32)+
                bias.astype(np.float32)).astype(np.float16)
    def rope(self,q,k,start):
        d=self.spec.head_dim
        frequency=1.0/(10000**(np.arange(0,d,2,dtype=np.float32)/d))
        pos=np.arange(start,start+q.shape[2],dtype=np.float32)
        angle=pos[:,None]*frequency[None,:]
        angle=np.concatenate((angle,angle),axis=-1)[None,None,:,:]
        c,s=np.cos(angle),np.sin(angle)
        def rotate(x):
            f=x.astype(np.float32)
            half=d//2
            other=np.concatenate((-f[...,half:],f[...,:half]),axis=-1)
            return (f*c+other*s).astype(np.float16)
        return rotate(q),rotate(k)
    def embed(self,tokens,start,*,embedding=None):
        spec=self.spec
        if embedding is None:
            embedding=self.weights.get("token_embedding",(spec.vocab,spec.hidden))
        x=embedding[tokens].copy()
        t=tokens.shape[1]
        if spec.architecture=="gpt2":
            positions=self.weights.get("position_embedding",(spec.max_sequence,spec.hidden))
            x=(x.astype(np.float32)+positions[start:start+t]).astype(np.float16)
        self.exec.gpu_op("embedding",-1,x,read_bytes=x.nbytes,write_bytes=x.nbytes)
        return x

    def forward_layer(self,x,cache,parameter_layer,start,*,cache_layer=None):
        """Run a complete decoder layer on its input activation and logical KV state."""
        spec=self.spec
        b,t,_=x.shape
        layer=parameter_layer if cache_layer is None else cache_layer
        residual=x
        a=self.normalize(x,parameter_layer,"attention")
        self.exec.gpu_op("norm_attention",layer,a,read_bytes=a.nbytes+self.norm_parameter_bytes)
        qkv=self.exec.linear("qkv",layer,a,
                             self.weight(parameter_layer,"qkv",3*spec.hidden,spec.hidden),**self.linear_parameters(parameter_layer,"qkv"))
        # Checkpoint biases are included above; deterministic mode uses zeros/ones.
        qkv=qkv.reshape(b,t,3,spec.heads,spec.head_dim)
        q,k,v=[qkv[:,:,i].transpose(0,2,1,3).copy() for i in range(3)]
        if spec.architecture=="llama":
            q,k=self.rope(q,k,start)
            self.exec.gpu_op("rope",layer,q,elements=q.size+k.size,
                             read_bytes=q.nbytes+k.nbytes,write_bytes=q.nbytes+k.nbytes)
        pastk,pastv=cache.write(layer,k,v,start)
        self.exec.kv_update(layer,k,v,start,cache)
        scores=self.exec.scores(layer,pastk,q)
        scores=(scores.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16)
        self.exec.gpu_op("attention_scale",layer,scores)
        mask=np.arange(start+t)[None,:]<=np.arange(start,start+t)[:,None]
        prob=softmax(scores,mask[None,None,:,:])
        self.exec.gpu_op("softmax",layer,prob)
        context=self.exec.values(layer,pastv,prob)
        self.last_attention[parameter_layer]=prob.copy()
        context=context.transpose(0,2,1,3).reshape(b,t,spec.hidden)
        x=self.exec.linear("projection",layer,context,
                           self.weight(parameter_layer,"projection",spec.hidden,spec.hidden),**self.linear_parameters(parameter_layer,"projection"))
        x=(x.astype(np.float32)+residual.astype(np.float32)).astype(np.float16)
        self.exec.gpu_op("residual_attention",layer,x)
        residual=x
        a=self.normalize(x,parameter_layer,"ffn")
        self.exec.gpu_op("norm_ffn",layer,a,read_bytes=a.nbytes+self.norm_parameter_bytes)
        up=self.exec.linear("ffn_up",layer,a,
                            self.weight(parameter_layer,"ffn_up",spec.intermediate,spec.hidden),**self.linear_parameters(parameter_layer,"ffn_up"))
        if spec.architecture=="llama":
            gate=self.exec.linear("ffn_gate",layer,a,
                                 self.weight(parameter_layer,"ffn_gate",spec.intermediate,spec.hidden))
            gf=gate.astype(np.float32)
            up=(up.astype(np.float32)*gf/(1+np.exp(-gf))).astype(np.float16)
            self.exec.gpu_op("silu_gate",layer,up)
        else:
            up=gelu(up)
            self.exec.gpu_op("gelu",layer,up)
        x=self.exec.linear("ffn_down",layer,up,
                           self.weight(parameter_layer,"ffn_down",spec.hidden,spec.intermediate),**self.linear_parameters(parameter_layer,"ffn_down"))
        x=(x.astype(np.float32)+residual.astype(np.float32)).astype(np.float16)
        self.exec.gpu_op("residual_ffn",layer,x)
        return x

    def finish(self,x,*,embedding=None):
        spec=self.spec
        x=self.normalize(x,-1,"final")
        self.exec.gpu_op("norm_final",-1,x,read_bytes=x.nbytes+self.norm_parameter_bytes)
        self.last_hidden=x.copy()
        output_name="token_embedding" if spec.architecture=="gpt2" else "lm_head"
        output_weight=embedding if spec.architecture=="gpt2" else None
        if output_weight is None:
            output_weight=self.weights.get(output_name,(spec.vocab,spec.hidden))
        logits=self.exec.linear("lm_head",-1,x,output_weight)
        self.exec.gpu_op("argmax",-1,logits)
        return logits

    def forward(self,tokens,cache):
        start=cache.length
        end=start+tokens.shape[1]
        if end>self.spec.max_sequence:raise ValueError("position exceeds model limit")
        embedding=self.weights.get("token_embedding",(self.spec.vocab,self.spec.hidden))
        x=self.embed(tokens,start,embedding=embedding)
        for layer in range(self.spec.layers):
            x=self.forward_layer(x,cache,layer,start)
        logits=self.finish(x,embedding=embedding)
        cache.length=end
        return logits


def check_decode_workload(calls,spec,steps,input_length,batch):
    """Verify all decoder layers and shapes independently of timing mode."""
    per_layer=["qkv","projection","ffn_up","ffn_down","attention_scores",
               "attention_values","kv_update","norm_attention","norm_ffn",
               "attention_scale","softmax","residual_attention","residual_ffn"]
    per_layer+=(["gelu"] if spec.architecture=="gpt2" else ["ffn_gate","silu_gate","rope"])
    checks=[]
    for step in range(steps):
        selected=[c for c in calls if c["phase"]=="decode" and c["token"]==step]
        for name in per_layer:
            actual=[c for c in selected if c["name"]==name]
            if len(actual)!=spec.layers or {c["layer"] for c in actual}!=set(range(spec.layers)):
                raise RuntimeError(f"Incomplete {name} workload at token {step}")
        for name in ["embedding","norm_final","lm_head","argmax"]:
            if sum(c["name"]==name for c in selected)!=1:
                raise RuntimeError(f"Incorrect {name} calls at token {step}")
        seq=input_length+step
        shapes={"qkv":[3*spec.hidden,spec.hidden],"projection":[spec.hidden,spec.hidden],
                "ffn_up":[spec.intermediate,spec.hidden],"ffn_down":[spec.hidden,spec.intermediate],
                "ffn_gate":[spec.intermediate,spec.hidden],"lm_head":[spec.vocab,spec.hidden]}
        for c in selected:
            if c["name"] in shapes and c.get("weight_shape")!=shapes[c["name"]]:
                raise RuntimeError("Incorrect linear weight shape: "+c["name"])
            if c["name"] in ("attention_scores","attention_values"):
                if c["shape"]!=[batch,spec.heads,seq,spec.head_dim]:
                    raise RuntimeError("Incorrect attention/KV growth")
            if c["name"]=="kv_update":
                if c["shape"]!=[batch,spec.heads,1,spec.head_dim] or c["start"]!=seq-1:
                    raise RuntimeError("Decode must append exactly one token per layer")
        checks.append(dict(token=step,layer_count=spec.layers,context_length=seq,
                           calls=len(selected),complete=True))
    return checks
