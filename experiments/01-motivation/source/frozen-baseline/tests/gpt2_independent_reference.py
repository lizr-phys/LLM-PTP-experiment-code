"""Independent dense GPT2 forward, directly using raw checkpoint Conv1D tensors.

No Transformer.forward, Weights.get, KVCache or executor hooks are reused.
FP16 storage boundaries match the simulator's functional GPU convention.
"""
import numpy as np

def full_reference(ids,weights):
    cfg=weights.config;store=weights.file;prefix=weights.prefix
    b,t=ids.shape;hidden=cfg["n_embd"];heads=cfg["n_head"];dim=hidden//heads
    def parameter(key):
        return np.asarray(store.get(prefix+key),dtype=np.float16).astype(np.float32)
    def dense(x,key):
        # HF Conv1D storage is [input,output], so this path never transposes W.
        return (x.astype(np.float32)@parameter(key+".weight")+parameter(key+".bias")).astype(np.float16)
    def norm(x,key):
        f=x.astype(np.float32);mean=f.mean(-1,keepdims=True)
        variance=np.square(f-mean).mean(-1,keepdims=True)
        return ((f-mean)/np.sqrt(variance+cfg["layer_norm_epsilon"])*
                parameter(key+".weight")+parameter(key+".bias")).astype(np.float16)
    embedding=parameter("wte.weight")
    x=(embedding[ids]+parameter("wpe.weight")[np.arange(t)]).astype(np.float16)
    keys=[];values=[]
    for layer in range(cfg["n_layer"]):
        base=f"h.{layer}."
        residual=x.copy()
        projected=dense(norm(x,base+"ln_1"),base+"attn.c_attn")
        q,k,v=np.split(projected,3,axis=-1)
        q=q.reshape(b,t,heads,dim).transpose(0,2,1,3)
        k=k.reshape(b,t,heads,dim).transpose(0,2,1,3)
        v=v.reshape(b,t,heads,dim).transpose(0,2,1,3)
        keys.append(k.copy());values.append(v.copy())
        score=(q.astype(np.float32)@k.astype(np.float32).swapaxes(-1,-2)).astype(np.float16)
        score=(score.astype(np.float32)/np.sqrt(dim)).astype(np.float16).astype(np.float32)
        score=np.where(np.tril(np.ones((t,t),bool)),score,-np.inf)
        score-=score.max(-1,keepdims=True)
        exp=np.exp(score);prob=(exp/exp.sum(-1,keepdims=True)).astype(np.float16)
        context=(prob.astype(np.float32)@v.astype(np.float32)).astype(np.float16)
        context=context.transpose(0,2,1,3).reshape(b,t,hidden)
        x=(residual.astype(np.float32)+dense(context,base+"attn.c_proj").astype(np.float32)).astype(np.float16)
        residual=x.copy()
        a=dense(norm(x,base+"ln_2"),base+"mlp.c_fc").astype(np.float32)
        activation=(.5*a*(1+np.tanh(np.sqrt(2/np.pi)*(a+.044715*a*a*a)))).astype(np.float16)
        x=(residual.astype(np.float32)+dense(activation,base+"mlp.c_proj").astype(np.float32)).astype(np.float16)
    x=norm(x,"ln_f")
    return dict(logits=(x.astype(np.float32)@embedding.T).astype(np.float16),
                hidden=x,k=np.stack(keys),v=np.stack(values))
