"""Necessary Llama numerical and model-shape checks, without a large run."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paise.model import Transformer,ModelSpec,KVCache,Weights,SPECS,check_decode_workload
from llama_independent_reference import full_reference

class LlamaTests(unittest.TestCase):
    def test_cached_decode_against_independent_dense(self):
        spec=ModelSpec("llama_reference_fixture",2,32,4,88,67,32,"llama")
        model=Transformer(spec,7);reference_weights=Weights(7,method="quantile16")
        context=np.array([[23,17,42]],np.int64);cache=KVCache(spec,1,8)
        model.forward(context[:,:-1],cache)
        for step in range(2):
            model.exec.phase="decode";model.exec.token=step
            got=model.forward(context[:,-1:],cache)[:,-1]
            ref=full_reference(context,spec,reference_weights)
            np.testing.assert_allclose(got,ref["logits"][:,-1],rtol=0,atol=.003)
            np.testing.assert_allclose(model.last_hidden[:,-1],ref["hidden"][:,-1],rtol=0,atol=.004)
            np.testing.assert_allclose(cache.k[...,:cache.length,:],ref["k"],rtol=0,atol=.001)
            np.testing.assert_allclose(cache.v[...,:cache.length,:],ref["v"],rtol=0,atol=.001)
            self.assertTrue(np.array_equal(np.argmax(got,-1),np.argmax(ref["logits"][:,-1],-1)))
            self.assertGreater(np.count_nonzero(got),0)
            context=np.concatenate((context,np.argmax(got,-1)[:,None]),axis=1)
        self.assertTrue(all(x["complete"] for x in check_decode_workload(model.exec.calls,spec,2,3,1)))

    def test_weight_regeneration_and_gpt2_seed_compatibility(self):
        import hashlib
        old=Weights(7).get("regression",(8,4))
        self.assertEqual(hashlib.sha256(old.tobytes()).hexdigest(),
                         "47e75cc6a230d9635093fca4ee4aac53c07c284bcea1d90984eca4aa58cd3c7f")
        stream=Weights(7,cache_bytes=1,method="quantile16")
        a=stream.get("uncached",(17,19))
        np.testing.assert_array_equal(a,stream.get("uncached",(17,19)))
        self.assertEqual(a.dtype,np.float16)
        self.assertTrue(np.isfinite(a).all() and (a>0).any() and (a<0).any())

    def test_rope_128_dimensions_and_position(self):
        spec=SPECS["llama2_7b"];model=Transformer(spec,7)
        rng=np.random.default_rng(9);q=rng.normal(0,.1,(1,32,2,128)).astype(np.float16)
        k=rng.normal(0,.1,q.shape).astype(np.float16)
        gotq,gotk=model.rope(q,k,255)
        frequency=10000**(-np.arange(64,dtype=np.float32)*2/128)
        angle=np.arange(255,257,dtype=np.float32)[:,None]*frequency
        phase=(np.cos(angle)+1j*np.sin(angle)).astype(np.complex64)[None,None]
        for original,got in [(q,gotq),(k,gotk)]:
            z=(original[...,:64].astype(np.float32)+1j*original[...,64:].astype(np.float32))*phase
            expected=np.concatenate((z.real,z.imag),-1).astype(np.float16)
            np.testing.assert_allclose(got,expected,rtol=0,atol=.0003)

    def test_full_spec_and_parameter_count(self):
        s=SPECS["llama2_7b"]
        self.assertEqual((s.layers,s.hidden,s.heads,s.head_dim,s.intermediate,s.vocab,s.max_sequence),
                         (32,4096,32,128,11008,32000,4096))
        count=2*s.vocab*s.hidden+s.layers*(4*s.hidden*s.hidden+3*s.hidden*s.intermediate+2*s.hidden)+s.hidden
        self.assertEqual(count,6738415616)

    def test_bad_linear_shape_is_rejected(self):
        spec=ModelSpec("fixture",1,32,4,88,67,32,"llama")
        m=Transformer(spec,7);c=KVCache(spec,1,4)
        m.exec.phase="decode";m.exec.token=0;m.forward(np.array([[2]]),c)
        calls=[dict(x) for x in m.exec.calls]
        next(x for x in calls if x["name"]=="ffn_gate")["weight_shape"]=[88,16]
        with self.assertRaisesRegex(RuntimeError,"weight shape"):
            check_decode_workload(calls,spec,1,1,1)

if __name__=="__main__":unittest.main()
