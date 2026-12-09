"""Run the fixed-route native ATU arm on the normal gem5/PIM entry."""
import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import site
import sys

ROOT = Path(__file__).resolve().parents[2]
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path.insert(0, str(ROOT / "src"))

from paise import experiment, pretrained
from paise.atu_pipeline import NativeAtuExecutor

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--atu-parameters", type=Path)
parser.add_argument("--probe-layers", type=int)
args, forwarded = parser.parse_known_args(sys.argv[1:])
if args.probe_layers is not None:
    spec = experiment.SPECS["gpt2_small"]
    if not 1 <= args.probe_layers <= spec.layers:
        parser.error("Probe layer count must fit GPT-2")
    probe = replace(spec, layers=args.probe_layers)

    class ProbeCheckpoint(pretrained.GPT2Weights):
        """Validate the original checkpoint, then exercise its layer prefix."""

        def validate_spec(self, requested):
            if requested != probe:
                raise ValueError("Only the declared GPT-2 layer prefix is supported")
            super().validate_spec(spec)

    pretrained.GPT2Weights = ProbeCheckpoint
    experiment.SPECS["gpt2_small"] = probe
if args.atu_parameters:
    parameters = json.loads(args.atu_parameters.read_text())["atu_parameters"]
    experiment.PaiseExecutor = partial(NativeAtuExecutor, atu_parameters=parameters)
experiment.main(forwarded)
