#!/usr/bin/env python3
"""Export cumulative + incremental M1 patches without changing vendor indexes."""
import json,os,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run(args,cwd,env=None):
    return subprocess.check_output(args,cwd=cwd,env=env)
def main():
    sources=json.loads((ROOT/"configs/sources.json").read_text())
    (ROOT/".work").mkdir(exist_ok=True)
    entries=[]
    for key,prefix in [("pimsimulator","pimsimulator"),("integration","integration")]:
        directory=ROOT/sources[key]["directory"]
        with tempfile.TemporaryDirectory(dir=ROOT/".work") as tmp:
            env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/"index"))
            subprocess.run(["git","read-tree","HEAD"],cwd=directory,env=env,check=True)
            subprocess.run(["git","apply","--cached",str(ROOT/f"patches/{prefix}-stage1.patch")],cwd=directory,env=env,check=True)
            incremental=run(["git","diff","--binary","--ignore-submodules=all"],directory,env)
            (ROOT/f"patches/{prefix}-stage1-to-m1.patch").write_bytes(incremental)
            # Stage1 adds files that remain untracked in the real vendor index.
            # Update this virtual index so cumulative exports include those files.
            subprocess.run(["git","add","-u"],cwd=directory,env=env,check=True)
            cumulative=run(["git","diff","--cached","HEAD","--binary","--ignore-submodules=all"],directory,env)
            (ROOT/f"patches/{prefix}-m1.patch").write_bytes(cumulative)
        entries.append(dict(key=key,cumulative=f"{prefix}-m1.patch",incremental=f"{prefix}-stage1-to-m1.patch"))
    (ROOT/"patches/manifest.json").write_text(json.dumps(dict(schema_version=1,entries=entries),indent=2))
    print("Exported M1 patches; stage1 files preserved")
if __name__=="__main__":main()
