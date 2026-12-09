#!/usr/bin/env python3
"""Compile only the wrapper with its exact SCons dry-run command."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    command=json.loads((ROOT/"reports/gem5-wrapper-compile-command.json").read_text())
    assert command[0] in ("g++","/usr/bin/g++") and "-c" in command
    assert command[command.index("-o")+1]=="build/X86/mem/pimsim_wrapper.o"
    assert command[-1]=="src/mem/pimsim_wrapper.cc"
    assert "-Iext/pimsim/PIMSimulator/src" in command
    return subprocess.run(command,cwd=ROOT/"vendor/gem5-pim").returncode
if __name__=="__main__":raise SystemExit(main())
