#!/usr/bin/env python3
"""Read-only live audit. Prints JSON; use run_logged.py to retain it."""
import json
from pathlib import Path
import shutil
import sys

from run_logged import ROOT, capture, git_state, sha256


def main():
    if sys.platform != "linux":
        raise SystemExit("Run the environment audit on Ubuntu")
    sources = json.loads((ROOT / "configs/sources.json").read_text(encoding="utf-8"))
    originals = {}
    for key, entry in sources.items():
        if isinstance(entry, dict) and "original_ubuntu_directory" in entry:
            directory = Path(entry["original_ubuntu_directory"])
            originals[key] = git_state(directory) if directory.is_dir() else {"missing": str(directory)}
    integration = ROOT / sources["integration"]["directory"]
    backend = ROOT / sources["pimsimulator"]["directory"]
    files = {}
    for base, relatives in ((integration, [".gitmodules", "src/mem/pimsim.cc", "src/mem/pimsim.hh",
                                         "src/mem/pimsim_wrapper.cc", "src/mem/pimsim_wrapper.hh",
                                         "src/dev/pim/pim_ctrl.cc", "src/dev/pim/pim_ctrl.hh", "src/mem/SConscript",
                                         "tests/test-progs/pim_runtime/pim_llm_decode_bench.c"]),
                            (backend, ["system_hbm.ini", "system_hbm_1ch.ini", "system_hbm_64ch.ini",
                                       "ini/HBM2_samsung_2M_16B_x64.ini", "lib/npy.h", "src/PIMCmd.h",
                                       "src/MultiChannelMemorySystem.cpp", "src/MemoryController.cpp",
                                       "src/tests/KernelTestCases.cpp", "src/tests/KernelTestCases.h"]),
                            (ROOT, ["CMakeLists.txt", "tests/backend_probe.cpp", "tests/mmio_negative_test.c"])):
        for relative in relatives:
            path = base / relative
            files[str(path.relative_to(ROOT))] = sha256(path) if path.is_file() else None
    probes = {
        "os": ["cat", "/etc/os-release"], "ip": ["ip", "-4", "addr", "show", "ens33"],
        "identity": ["id", "-un"], "compiler": ["g++", "--version"],
        "python": ["python3", "--version"], "scons": ["scons", "--version"],
        "cmake": ["cmake", "--version"], "make": ["make", "--version"],
        "dependency_versions": ["pkg-config", "--modversion", "python3-embed", "zlib", "protobuf"],
        "disk": ["df", "-h", str(ROOT)], "memory": ["free", "-h"], "cpu_count": ["nproc"],
        "pci": ["lspci"], "submodule": ["git", "submodule", "status"],
    }
    report = {"sources": sources, "original_repositories": originals,
              "live": {name: capture(argv, integration) for name, argv in probes.items()},
              "optional_gpu_tools": {name: shutil.which(name) for name in ("hipcc", "rocminfo")},
              "gem5_binary_exists": (integration / "build/X86/gem5.opt").is_file(),
              "source_sha256": files}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
