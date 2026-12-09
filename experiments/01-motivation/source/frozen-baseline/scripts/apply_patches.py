#!/usr/bin/env python3
"""Revision-pinned, idempotent patch application; reject ambiguous local edits."""
import argparse,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def check(directory,patch,reverse=False):
    return subprocess.run(["git","apply",*( ["--reverse"] if reverse else [] ),
                           "--check",str(patch)],cwd=directory,capture_output=True).returncode==0

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args();sources=json.loads((ROOT/"configs/sources.json").read_text())
    manifest=ROOT/"patches/manifest.json"
    entries=json.loads(manifest.read_text())["entries"] if manifest.exists() else [
        dict(key=key,cumulative=name) for key,name in [("pimsimulator","pimsimulator-stage1.patch"),("integration","integration-stage1.patch")]]
    for entry in entries:
        directory=ROOT/sources[entry["key"]]["directory"]
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=directory,text=True).strip()
        subprocess.run(["git","merge-base","--is-ancestor",sources[entry["key"]]["commit"],revision],cwd=directory,check=True)
        cumulative=ROOT/"patches"/entry["cumulative"]
        if check(directory,cumulative,True):
            print("Already applied:",cumulative.name);continue
        patch=cumulative
        if not check(directory,patch):
            patch=ROOT/"patches"/entry.get("incremental","missing")
            if not patch.is_file() or not check(directory,patch):
                raise SystemExit("Patch state conflicts with local edits; preserve work and inspect: "+str(directory))
        if args.check_only:print("Can apply:",patch.name)
        else:
            subprocess.run(["git","apply",str(patch)],cwd=directory,check=True)
            print("Applied:",patch.name)
if __name__=="__main__":main()
