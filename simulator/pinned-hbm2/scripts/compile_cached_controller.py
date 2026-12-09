#!/usr/bin/env python3
"""Execute exact SCons compiler command for the modified controller."""
import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
command=json.loads((root/"reports/gem5-controller-compile-command.json").read_text())
assert command[0]=="g++" and command[command.index("-o")+1]=="build/X86/dev/pim/pim_ctrl.o" and "-c" in command
raise SystemExit(subprocess.run(command,cwd=root/"vendor/gem5-pim").returncode)
