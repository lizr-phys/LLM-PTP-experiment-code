import json,os,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sources=json.loads((root/"configs/sources.json").read_text())
entries=json.loads((root/"patches/manifest.json").read_text())["entries"]
for entry in entries:
    directory=root/sources[entry["key"]]["directory"]
    with tempfile.TemporaryDirectory(dir=root/".work") as tmp:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/"index"))
        def git(*args):return subprocess.check_output(["git",*args],cwd=directory,env=env)
        git("read-tree","HEAD")
        git("apply","--cached",str(root/"patches"/entry["cumulative"]))
        cumulative=git("write-tree")
        git("read-tree","HEAD")
        git("apply","--cached",str(root/"patches"/(entry["key"]+"-stage1.patch")))
        git("apply","--cached",str(root/"patches"/entry["incremental"]))
        assert git("write-tree")==cumulative,"Incremental and cumulative patches disagree"
print("PATCH_STATES_RESULT",json.dumps(dict(passed=True,paths="original and stage1; virtual index only")))
