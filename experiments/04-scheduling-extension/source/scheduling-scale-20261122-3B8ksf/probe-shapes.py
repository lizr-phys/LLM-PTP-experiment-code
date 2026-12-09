"""Measure numerical resident PIM paths for selected shapes on the existing backend."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path("/home/lizr/projects/PAISE")
ARCHIVE = ROOT / "results/scheduling-live-20261120"
sys.path.insert(0, str(ARCHIVE))
import attention_live as live


def parse_shape(value):
    batch, context, capacity = (int(part) for part in value.split(":"))
    if batch <= 0 or context <= 0 or capacity < context:
        raise argparse.ArgumentTypeError("Expected positive B:C:capacity with capacity >= C")
    return batch, context, capacity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(live.SPECS), required=True)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--shape", type=parse_shape, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    opts = parser.parse_args()
    spec = live.SPECS[opts.model]
    if max(shape[2] for shape in opts.shape) > spec.max_sequence:
        raise ValueError("Shape exceeds supported model positions")
    opts.output.mkdir(parents=True, exist_ok=False)
    hardware = live.Hardware(opts.hardware)
    backend = live.Gem5Backend(hardware, ROOT)
    live.install(ROOT, ARCHIVE / "dla-cache", opts.output / "dla-cache.json")
    live.SPECS[opts.model] = replace(spec, layers=1)
    for batch, context, capacity in opts.shape:
        args = SimpleNamespace(model=opts.model, batch=batch, context=context, capacity=capacity,
                               growth=False, steps=2, warmup=False, gpu_penalties=dict.fromkeys(live.OPS, 0))
        dest = opts.output / f"b{batch}-c{context}-k{capacity}"
        dest.mkdir()
        record = live.run_arm(args, hardware, backend, "profile", opts.seed, args.steps, dest)
        live.write_json(dest / "case.json", {
            "scope": "One representative layer; numerical PIM validation and modeled GPU cost",
            "hardware": str(opts.hardware.resolve()), "source_layers": spec.layers,
            "tick_hz": hardware.tick_hz, "timing_file": str(dest / "profile.csv"),
            "device_ticks": record["device_ticks"]
        })
    backend.dump_stats()


if __name__ in ("__main__", "__m5_main__"):
    main()
