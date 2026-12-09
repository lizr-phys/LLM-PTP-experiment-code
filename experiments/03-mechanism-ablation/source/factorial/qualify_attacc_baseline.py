"""Check whether the author GPU model reproduces the common reference."""
from copy import deepcopy
import json
from math import isclose
from pathlib import Path
import sys


def profile(System, config, info):
    model = System(deepcopy(config), info)
    perf = []
    model.simulate(8, 767, 17, perfs=perf, pipe=False,
                   parallel_ff=False, power_constraint=False)
    decoder = model.model.gen_decoder
    assert len(decoder) == 16 and model.model.ndec == 12
    assert [next(op.n for op in block if op.name == "score") for block in decoder] == list(range(768, 784))
    step_ms = [12000*sum(op.exec_time for op in block) for block in decoder]
    prefill_ms = 12000*sum(op.exec_time for op in model.model.sum_decoder)
    return {"step_ms": step_ms, "decode_ms": sum(step_ms), "prefill_ms": prefill_ms,
            "total_ms": prefill_ms+sum(step_ms), "decode_ops": [op.name for op in decoder[0]]}


def main():
    local, previous, author = (Path(value).resolve() for value in sys.argv[1:4])
    sys.path.insert(0, str(author))
    from src.config import make_xpu_config
    from src.system import System
    from src.type import DataType, GPUType

    native = json.loads((local/"gpu-only/result.json").read_text())
    hardware_path = previous.parent/"reproduction-active-output-20261117/source-pinned-b8/configs/hardware/gpu_trace_iccd_1000.json"
    hardware = json.loads(hardware_path.read_text())
    gpu = hardware["gpu"]
    peak = gpu["clock_mhz"]*1_000_000*gpu["compute_units"]*gpu["fp16_matrix_flops_per_cu_cycle"]
    configured = make_xpu_config(GPUType.A100a,num_gpu=1)["GPU"]
    profile_fields = {"OFF_MEM_BW_PER_DEVICE": gpu["memory_bandwidth_GBs"]*1_000_000_000,
                      "FLOPS_PER_DEVICE": peak, "L2_CAP_PER_DEVICE": hardware["gpu_trace"]["l2_bytes"]}
    info = {"name": "GPT-2-small", "ndec": 12, "hdim": 768, "num_heads": 12,
            "dhead":64, "ff_scale":4, "gqa_size":1, "dtype": DataType.W16A16}
    native_reference = {"decode_ms": native["timing"]["simulated_ticks"]*1000/hardware["tick_hz"],
                        "total_ms": native["timing"]["end_tick"]*1000/hardware["tick_hz"]}
    standard = profile(System, configured, info)
    adjusted = profile(System, configured | profile_fields, info)
    assert isclose(standard["decode_ms"], 6.824114255108062, abs_tol=1e-10)
    matches = all(isclose(adjusted[key], native_reference[key], rel_tol=1e-9)
                  for key in ("decode_ms", "total_ms"))
    result = {"model": "GPT-2-small", "layers":12, "batch":8, "prompt_tokens":768, "decode_steps":16,
              "common_reference": native_reference, "author_default": standard,
              "author_adjusted": adjusted, "adjusted_gpu_fields": profile_fields, "matches": matches}
    with (local/"attacc-baseline-check.json").open("x") as out:
        json.dump(result,out,indent=2)
        out.write("\n")
    print("GPU-only decode ms (native, author default, author adjusted):",
          native_reference["decode_ms"], standard["decode_ms"], adjusted["decode_ms"])
    print("GPU-only total ms (native, author default, author adjusted):",
          native_reference["total_ms"], standard["total_ms"], adjusted["total_ms"])
    print("Same reference:",matches)


if __name__ == "__main__":
    main()
