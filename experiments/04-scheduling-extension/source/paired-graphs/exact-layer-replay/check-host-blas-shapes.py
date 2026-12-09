"""Qualify host-only BLAS shortcuts on real shapes and frozen activations."""
import hashlib
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np

from paise.model import SPECS, Transformer, rms_norm

HERE = Path(__file__).resolve().parent
OPERATIONS = ("qkv", "projection", "ffn_up", "ffn_gate", "ffn_down")


def time_call(operation):
    cpu = process_time()
    wall = monotonic()
    result = operation()
    return result, {"cpu_s": process_time() - cpu, "wall_s": monotonic() - wall}


def bits_match(a, b):
    return int(np.count_nonzero(a.view(np.uint16) != b.view(np.uint16)))


def main():
    witness = json.loads((HERE / "native-layer-timing.json").read_text())
    model = Transformer(SPECS["llama2_7b"], seed=witness["shape"]["weight_seed"], cache_bytes=0)
    first = witness["checkpoints"][0]
    with np.load(HERE / first["path"], allow_pickle=False) as archive:
        prefix = archive["prefill"][:, :64].copy()
        tail = archive["prefill"][:, -63:].copy()
        decode = archive["original"][:, :1].copy()
    layer = first["native_layers"]
    h, m = model.spec.hidden, model.spec.intermediate
    full_shapes = dict(zip(OPERATIONS, ((3*h,h), (h,h), (m,h), (m,h), (h,m)), strict=True))
    rows = []
    for name, (outputs, inputs) in full_shapes.items():
        weight = model.weight(layer, name, outputs, inputs)
        fp32, conversion = time_call(lambda: weight.astype(np.float32))
        for size, real in ((64,prefix), (63,tail), (1,decode)):
            x = rms_norm(real)
            if inputs != h:
                # Exercise distinct actual activation values at the wider FFN input shape.
                x = np.concatenate((x, x[:,:,::-1], x[:,:,:inputs-2*h]), axis=-1)
            a, old_t = time_call(lambda: (x.astype(np.float32) @ weight.astype(np.float32).T).astype(np.float16))
            b, keep_t = time_call(lambda: (x.astype(np.float32) @ fp32.T).astype(np.float16))
            c, flat_t = time_call(lambda: (x.reshape(-1, inputs).astype(np.float32) @ fp32.T)
                                  .reshape(a.shape).astype(np.float16))
            cached_mismatches = bits_match(a, b)
            if cached_mismatches:
                raise ValueError(f"Persistent FP32 copy changed {name}, {size} output")
            row = dict(operation=name, batch=real.shape[0], tokens_per_item=size, inputs=inputs,
                       outputs=outputs, values=a.size, ref_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                       reference=old_t, cached=keep_t, flat=flat_t, cache_fp32_conversion=conversion,
                       cached_mismatches=cached_mismatches, flat_mismatches=bits_match(a,c))
            rows.append(row)
            print(json.dumps(row), flush=True)
        del weight, fp32
    result=dict(status="passed", scoped_numeric_check="Existing physical FP16 input and weights, same FP32 CPU BLAS",
                source_input_sha256=first["input_sha256"], seed=witness["shape"]["weight_seed"],
                all_cache_bitwise_match=True, rows=rows,
                reusable_flat_all_shapes=all(row["flat_mismatches"]==0 for row in rows))
    with (HERE / "blas-shape-check.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()

