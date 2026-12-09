"""Raw-checkpoint incremental GPU arithmetic reference, no production graph/cache.

The arithmetic contract explicitly states FP16 storage and FP32 reduction order.
Matching execution granularity is needed to distinguish cache bugs from dense
recomputation's different floating-point reduction order. Does not replace the
separate dense oracle, and does not certify native GPU or PIM accuracy.
"""
import numpy as np

class RawCachedGPT2:
    def __init__(self, config, tensor_file, prefix="", matrix_storage="gpu", reduction="einsum"):
        if matrix_storage not in ("gpu","raw") or reduction not in ("einsum","matmul"):
            raise ValueError("explicit arithmetic variant required")
        self.cfg=config;self.file=tensor_file;self.prefix=prefix
        self.matrix_storage=matrix_storage;self.reduction=reduction
        self.length=0;self.keys={};self.values={};self.params={}
    def p(self,key):
        if key not in self.params:
            self.params[key]=np.array(self.file.get(self.prefix+key),dtype=np.float16,order="C")
        return self.params[key]
    def linear(self,x,key):
        raw=self.p(key+".weight")
        # Declare storage/FP32 evaluation contract independently from Weights.get.
        w=(np.ascontiguousarray(raw.T).astype(np.float32).T if self.matrix_storage=="gpu"
           else raw.astype(np.float32))
        y=np.matmul(x.astype(np.float32),w)
        y+=self.p(key+".bias").astype(np.float32)
        return y.astype(np.float16)
    def norm(self,x,key):
        a=x.astype(np.float32)
        mu=np.mean(a,axis=-1,keepdims=True)
        var=np.mean(np.square(a-mu),axis=-1,keepdims=True)
        return ((a-mu)/np.sqrt(var+self.cfg["layer_norm_epsilon"])*
                self.p(key+".weight").astype(np.float32)+self.p(key+".bias").astype(np.float32)).astype(np.float16)
    def forward(self,ids):
        b,t=ids.shape;h=self.cfg["n_head"];d=self.cfg["n_embd"]//h
        start=self.length
        if start+t>self.cfg["n_positions"]:raise ValueError("reference position overflow")
        embedding=self.p("wte.weight")
        x=(embedding[ids].astype(np.float32)+self.p("wpe.weight")[start:start+t]).astype(np.float16)
        for layer in range(self.cfg["n_layer"]):
            key=f"h.{layer}.";residual=x
            q,k,v=np.split(self.linear(self.norm(x,key+"ln_1"),key+"attn.c_attn"),3,axis=-1)
            q=q.reshape(b,t,h,d).transpose(0,2,1,3).copy()
            k=k.reshape(b,t,h,d).transpose(0,2,1,3).copy()
            v=v.reshape(b,t,h,d).transpose(0,2,1,3).copy()
            self.keys[layer]=(k if start==0 else np.concatenate((self.keys[layer],k),axis=2))
            self.values[layer]=(v if start==0 else np.concatenate((self.values[layer],v),axis=2))
            k=self.keys[layer];v=self.values[layer]
            if self.reduction=="einsum":
                score=np.einsum("bhsd,bhtd->bhts",k.astype(np.float32),q.astype(np.float32),optimize=True).astype(np.float16)
            else:
                score=np.matmul(q.astype(np.float32),k.astype(np.float32).swapaxes(-1,-2)).astype(np.float16)
            score=(score.astype(np.float32)/np.sqrt(d)).astype(np.float16).astype(np.float32)
            mask=np.arange(start+t)[None,:]<=np.arange(start,start+t)[:,None]
            score=np.where(mask[None,None],score,-np.inf)
            score-=score.max(axis=-1,keepdims=True)
            exponent=np.exp(score);prob=(exponent/exponent.sum(axis=-1,keepdims=True)).astype(np.float16)
            if self.reduction=="einsum":
                y=np.einsum("bhts,bhsd->bhtd",prob.astype(np.float32),v.astype(np.float32),optimize=True).astype(np.float16)
            else:y=np.matmul(prob.astype(np.float32),v.astype(np.float32)).astype(np.float16)
            y=y.transpose(0,2,1,3).reshape(b,t,self.cfg["n_embd"])
            x=(residual.astype(np.float32)+self.linear(y,key+"attn.c_proj").astype(np.float32)).astype(np.float16)
            residual=x
            a=self.linear(self.norm(x,key+"ln_2"),key+"mlp.c_fc").astype(np.float32)
            # The production contract evaluates x**3, not three reassociated products.
            activation=(.5*a*(1+np.tanh(np.sqrt(2/np.pi)*(a+.044715*np.power(a,3))))).astype(np.float16)
            x=(residual.astype(np.float32)+self.linear(activation,key+"mlp.c_proj").astype(np.float32)).astype(np.float16)
        hidden=self.norm(x,"ln_f")
        logits=np.matmul(hidden.astype(np.float32),embedding.astype(np.float32).T).astype(np.float16)
        self.length=start+t
        return dict(logits=logits,hidden=hidden)
    def final_kv(self):
        return dict(k=np.stack([self.keys[i] for i in range(self.cfg["n_layer"])]),
                    v=np.stack([self.values[i] for i in range(self.cfg["n_layer"])]))
