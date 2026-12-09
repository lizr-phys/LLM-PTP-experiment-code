"""Independent dense Llama-style reference with explicit FP16 boundaries.

It shares only deterministic parameter values with the implementation. No
Transformer, KVCache, executor, layout or PIM method is reused here.
Half-split RoPE is expressed with complex arithmetic to check the other path.
"""
import numpy as np

def full_reference(ids, spec, weights):
    b,t=ids.shape;h=spec.hidden;n=spec.heads;d=spec.head_dim
    def w(layer,name,rows,cols):
        scale=.02 / np.sqrt(2*spec.layers) if name in ("projection","ffn_down") else .02
        return weights.get(f"{layer}.{name}",(rows,cols),scale).astype(np.float32)
    def norm(x):
        f=x.astype(np.float32)
        return (f/np.sqrt(np.square(f).mean(-1,keepdims=True)+1e-6)).astype(np.float16)
    def dense(x,weight):
        return (x.astype(np.float32)@weight.T).astype(np.float16)
    def rotate(x):
        f=x.astype(np.float32);half=d//2
        frequency=np.power(np.float32(10000),-np.arange(half,dtype=np.float32)*2/d)
        angle=np.arange(t,dtype=np.float32)[:,None]*frequency
        phase=(np.cos(angle)+1j*np.sin(angle)).astype(np.complex64)
        z=(f[...,:half]+1j*f[...,half:]).astype(np.complex64)*phase[None,None]
        return np.concatenate((z.real,z.imag),axis=-1).astype(np.float16)
    x=weights.get("token_embedding",(spec.vocab,h))[ids].copy()
    keys=[];values=[]
    for layer in range(spec.layers):
        a=norm(x)
        q,k,v=np.split(dense(a,w(layer,"qkv",3*h,h)),3,axis=-1)
        q,k,v=[z.reshape(b,t,n,d).transpose(0,2,1,3) for z in (q,k,v)]
        q,k=rotate(q),rotate(k);keys.append(k.copy());values.append(v.copy())
        scores=(q.astype(np.float32)@k.astype(np.float32).swapaxes(-1,-2)).astype(np.float16)
        f=(scores.astype(np.float32)/np.sqrt(d)).astype(np.float16).astype(np.float32)
        f=np.where(np.tril(np.ones((t,t),bool)),f,-np.inf);f-=f.max(-1,keepdims=True)
        p=np.exp(f);p=(p/p.sum(-1,keepdims=True)).astype(np.float16)
        context=(p.astype(np.float32)@v.astype(np.float32)).astype(np.float16)
        context=context.transpose(0,2,1,3).reshape(b,t,h)
        x=(x.astype(np.float32)+dense(context,w(layer,"projection",h,h)).astype(np.float32)).astype(np.float16)
        a=norm(x)
        up=dense(a,w(layer,"ffn_up",spec.intermediate,h)).astype(np.float32)
        gate=dense(a,w(layer,"ffn_gate",spec.intermediate,h)).astype(np.float32)
        activated=(up*gate/(1+np.exp(-gate))).astype(np.float16)
        x=(x.astype(np.float32)+dense(activated,w(layer,"ffn_down",h,spec.intermediate)).astype(np.float32)).astype(np.float16)
    hidden=norm(x)
    return dict(logits=dense(hidden,weights.get("lm_head",(spec.vocab,h)).astype(np.float32)),
                hidden=hidden,k=np.stack(keys),v=np.stack(values))
