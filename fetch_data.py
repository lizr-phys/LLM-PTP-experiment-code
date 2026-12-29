"""Install the core data, optionally adding the numerical arrays."""

import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from verify_data import CORE, MANIFEST, verify

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/lizr-phys/LLM-PTP-experiment-code/releases/download/v1.0.0/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(source, destination, checksum):
    if digest(source) != checksum:
        raise ValueError(f"Checksum mismatch for {source.name}")
    with ZipFile(source) as archive:
        for item in archive.infolist():
            target = destination.parent / item.filename
            if not target.resolve().is_relative_to(destination) or item.is_dir():
                raise ValueError(f"Unexpected member {item.filename}")
            if target.exists():
                with archive.open(item) as stream:
                    if digest(target) != hashlib.file_digest(stream, "sha256").hexdigest():
                        raise FileExistsError(f"Keep this directory separate from previous data: {target}")
                continue
            target.parent.mkdir(exist_ok=True, parents=True)
            with archive.open(item) as stream, target.open("xb") as out:
                shutil.copyfileobj(stream, out, length=1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also install all numerical arrays")
    parser.add_argument("--from-dir", type=Path, help="Use ZIP files already downloaded to this folder")
    args = parser.parse_args()
    destination = ROOT / "data"
    if destination.is_symlink():
        raise ValueError("Use a regular data directory")
    hashes = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        checksum, name = line.split()
        hashes[name] = checksum
    manifest = destination / "manifest.csv"
    if manifest.exists() and digest(manifest) != MANIFEST:
        raise FileExistsError("Use a clean checkout to keep data editions separate.")
    complete = set()
    if manifest.exists():
        with manifest.open(encoding="utf-8", newline="") as inp:
            by_archive = {}
            for row in csv.DictReader(inp):
                path = destination / row["path"]
                by_archive.setdefault(row["archive"], []).append(path)
        complete = {name for name, files in by_archive.items() if all(p.is_file() for p in files)}
    names = [CORE]
    if args.all:
        names.extend(sorted(name for name in hashes if name.startswith("arrays-")))
    for name in names:
        if name in complete:
            continue
        print(f"Installing {name}", flush=True)
        if args.from_dir:
            install(args.from_dir / name, destination, hashes[name])
        else:
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / name
                with urlopen(URL + name, timeout=120) as response, local.open("xb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                install(local, destination, hashes[name])
    verify(lambda name: (destination / name).open("rb"), core_only=not args.all)


if __name__ == "__main__":
    main()
