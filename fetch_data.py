"""Install the paper data from the checksummed LLM-PTP release."""

import argparse
import csv
import hashlib
import io
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from verify_data import CORE, MANIFEST, PAPER_MANIFEST, verify

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/lizr-phys/LLM-PTP-experiment-code/releases/download/v1.0.0/"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paper_path(path):
    """Map a release member to the paper's data tree. Omit unrelated records."""
    if path == "input-map.csv" or path.startswith(("iccd/", "inputs/")):
        return path
    if not path.startswith("experiments/"):
        return None
    _, study, name = path.split("/", 2)
    number = study[:2]
    if number == "01":
        if name.startswith(("plot/layout-preparation-", "results/M1-GPT2-", "evidence/layout-preparation/")):
            return path
    elif number == "02":
        if name.startswith(("results/", "evidence/forced-pim-observations/",
                            "evidence/online-and-frozen-placement/", "evidence/confirmation-ledger/")):
            return path
    elif number == "03":
        if not name.startswith(("evidence/native-kernels/v-", "evidence/native-kernels/c-tail-")):
            return path
    elif number == "05":
        if name.startswith("results/gate/"):
            return path if name.startswith(("results/gate/b4-c768-k1024-", "results/gate/b8-c768-k1024-")) else None
        if not name.startswith("logs/"):
            return path
    elif number in {"07", "08"}:
        # The 16-stream and idle runs supply the two endpoints of Table VII.
        if name == "analysis/arms.csv" or name.startswith(tuple(
                f"results/ABC{arm}/" for arm in ("000", "100", "110", "101", "111"))):
            return path if number == "07" else f"experiments/08-idle-control/{name}"
        if number == "07" and name.startswith(("analysis/calibration.csv", "results/gpu-4-896-",
                                               "results/d4-896-975-", "results/d4-896-976-",
                                               "results/pack-4-896-975.", "results/pack-4-896-976.")):
            return path
    elif number == "09":
        if not name.startswith("logs/") or name.endswith(".exit"):
            return path
    elif number == "10" and name.startswith("results/gpt2_small-b8-k1024-p512-1024-s88731/"):
        return path
    elif number == "11" and name.startswith(("results/L1536/", "results/Lrepeat/",
                                             "analysis/L1536-", "analysis/Lrepeat-")):
        return path
    return None


def paper_manifest(original):
    """Keep the original digests and provenance for each selected record."""
    if hashlib.sha256(original).hexdigest() != MANIFEST:
        raise ValueError("Unexpected release manifest")
    rows = csv.DictReader(io.StringIO(original.decode("utf-8")))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, rows.fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        path = paper_path(row["path"])
        if path:
            writer.writerow(dict(row, path=path))
    return output.getvalue().encode("utf-8")


def install(source, destination, checksum):
    if digest(source) != checksum:
        raise ValueError(f"Checksum mismatch for {source.name}")
    with ZipFile(source) as archive:
        for item in archive.infolist():
            if not item.filename.startswith("data/") or item.is_dir():
                raise ValueError(f"Unexpected member {item.filename}")
            name = item.filename.removeprefix("data/")
            if name == "manifest.csv":
                selected = paper_manifest(archive.read(item))
                if hashlib.sha256(selected).hexdigest() != PAPER_MANIFEST:
                    raise ValueError("Unexpected paper manifest")
                manifest = destination / name
                if not manifest.exists():
                    destination.mkdir(exist_ok=True)
                    with manifest.open("xb") as out:
                        out.write(selected)
                continue
            path = paper_path(name)
            if path is None:
                continue
            target = destination / path
            if not target.resolve().is_relative_to(destination):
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
    if manifest.exists() and digest(manifest) != PAPER_MANIFEST:
        raise FileExistsError("Existing data use a different manifest. Use a fresh directory for the paper data.")

    def fetch(name):
        print(f"Installing {name}", flush=True)
        if args.from_dir:
            install(args.from_dir / name, destination, hashes[name])
        else:
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / name
                with urlopen(URL + name, timeout=120) as response, local.open("xb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                install(local, destination, hashes[name])

    if not manifest.exists():
        fetch(CORE)
    by_archive = {}
    with manifest.open(encoding="utf-8", newline="") as inp:
        for row in csv.DictReader(inp):
            by_archive.setdefault(row["archive"], []).append(destination / row["path"])
    for name, paths in sorted(by_archive.items()):
        if (name == CORE or args.all) and not all(p.is_file() for p in paths):
            fetch(name)
    verify(lambda name: (destination / name).open("rb"), core_only=not args.all)


if __name__ == "__main__":
    main()
