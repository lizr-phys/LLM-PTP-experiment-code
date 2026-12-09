#!/usr/bin/env python3
"""A activation-only CPU/resource diagnostic using unchanged pilot accounting."""
import argparse,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"src"),str(root/"tests"),str(root/"scripts")]
p=argparse.ArgumentParser(add_help=False);p.add_argument("--study",required=True);p.add_argument("--output",required=True)
known,_=p.parse_known_args()
if Path(known.output).exists():raise ValueError("Never overwrite a case")
from dla_profile_cache import install
install(root,Path(known.study).parent/"dla-cache",Path(known.output)/"dla-cache-audit.json")
import paise.ablation_pilot as pilot
from paise.ablation_fixed import FixedPimExecutor
pilot.PilotExecutor=FixedPimExecutor  # isolated worker only; production source unchanged
pilot.main(sys.argv[1:])

