"""Check identical arithmetic under token-first and layer-first evaluation."""
from dataclasses import replace
import json

import numpy as np

from paise.model import KVCache, ModelSpec, Transformer


def reference(spec, seed, tokens, prefix, chunk):
    model = Transformer(spec, seed)
    cache = KVCache(spec, tokens.shape[0], tokens.shape[1])
    for start in range(0, prefix, chunk):
        model.forward(tokens[:, start:min(prefix, start+chunk)], cache)
    return np.concatenate([
        model.forward(tokens[:, step:step+1], cache)
        for step in range(prefix, tokens.shape[1])], axis=1), cache


def staged(spec, seed, tokens, prefix, chunk):
    model = Transformer(spec, seed)
    embeddings = model.embed(tokens, 0)
    context, recent = embeddings[:, :prefix], embeddings[:, prefix:]
    shape = (tokens.shape[0], tokens.shape[1])
    final_cache = KVCache(spec, *shape)
    local_spec = replace(spec, layers=1)
    for layer in range(spec.layers):
        cache = KVCache(local_spec, *shape)
        next_context = np.empty_like(context)
        next_recent = np.empty_like(recent)
        for start in range(0, prefix, chunk):
            end = min(start+chunk, prefix)
            next_context[:, start:end] = model.forward_layer(
                context[:, start:end], cache, layer, start, cache_layer=0)
        for step in range(recent.shape[1]):
            next_recent[:, step:step+1] = model.forward_layer(
                recent[:, step:step+1], cache, layer, prefix+step, cache_layer=0)
        context, recent = next_context, next_recent
        final_cache.k[layer] = cache.k[0]
        final_cache.v[layer] = cache.v[0]
    return np.concatenate([
        model.finish(recent[:, step:step+1]) for step in range(recent.shape[1])], axis=1), final_cache


def check_orders():
    tests = 0
    for architecture in ("gpt2", "llama"):
        spec = ModelSpec("order-check", 3, 64, 4, 160, 197, 64, architecture)
        for seed, batch, prefix, steps, chunk in [(51,2,13,5,4), (68,3,17,3,8)]:
            tokens = np.random.default_rng(seed).integers(spec.vocab, size=(batch,prefix+steps))
            a, a_cache = reference(spec, seed, tokens, prefix, chunk)
            b, b_cache = staged(spec, seed, tokens, prefix, chunk)
            for x,y in ((a,b), (a_cache.k,b_cache.k), (a_cache.v,b_cache.v)):
                if not np.isfinite(x).all() or x.tobytes() != y.tobytes():
                    raise ValueError(f"Traversal changed {architecture} arithmetic in case {seed}")
            tests += 1
    print(json.dumps(dict(status="passed", cases=tests, models=["gpt2","llama"],
                          bitwise_identical=["decode logits", "all-layer canonical K/V"],
                          scope="Reduced numerical reference with FP16 storage and FP32 accumulation")))

