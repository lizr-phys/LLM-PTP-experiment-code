"""Capture sparse causal AS/AV operands from an ACTUAL full Transformer run."""
import numpy as np
from .motivation import dump_json,sha

class AttentionCapture:
    def __init__(self,contexts):
        self.contexts=sorted(set(contexts));self.arrays={};self.phases={}
    def scores(self,layer,k,q,phase):
        # Prefill has q length S0-1; decode has one query. Both are causal.
        end=k.shape[2];start=end-q.shape[2]
        for context in self.contexts:
            if start<context<=end:
                self.arrays[f"q_s{context}_l{layer}"]=q[:,:,context-start-1:context-start,:].copy()
                self.phases[context]=phase
    def values(self,layer,v,prob,phase):
        end=v.shape[2];start=end-prob.shape[2]
        for context in self.contexts:
            if start<context<=end:
                self.arrays[f"p_s{context}_l{layer}"]=prob[:,:,context-start-1:context-start,:context].copy()
                self.phases[context]=phase
    def save(self,out,spec):
        for context in self.contexts:
            for layer in range(spec.layers):
                for kind in ("q","p"):
                    if f"{kind}_s{context}_l{layer}" not in self.arrays:
                        raise RuntimeError("Requested causal snapshot was not captured")
        np.savez(out/"attention-inputs.npz",**self.arrays)
        dump_json(out/"attention-capture.json",dict(contexts=self.contexts,layers=spec.layers,
            origin="actual full Transformer prefill/decode",
            phase_by_context=self.phases,source_npz="numerical.npz",
            inputs_sha256=sha(out/"attention-inputs.npz"),
            caveat="Prefix checkpoints include prefill queries; offline replay is not a new autoregressive generation"))
