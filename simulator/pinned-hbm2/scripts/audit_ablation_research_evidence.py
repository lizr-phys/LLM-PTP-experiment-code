#!/usr/bin/env python3
"""Audit retained evidence, frozen sources, old failures and preservation."""
import argparse,hashlib,json,os,platform,subprocess
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--study",required=True);p.add_argument("--output",required=True);a=p.parse_args()
    s=Path(a.study).resolve();out=Path(a.output).resolve()
    assert s.is_relative_to(ROOT/"results") and out.is_relative_to(s)
    before=read(s/"before.json");head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    preserved=[dict(path=k,expected=h,actual=sha(ROOT/k)) for k,h in before["protected_sha256"].items()]
    assert head==before["head"] and all(x["expected"]==x["actual"] for x in preserved)
    # New source versions are archived when a documented reader/label correction
    # follows a completed run. Archives prove the old execution contract; they do
    # not make an old frozen queue resumable with a changed current script.
    versions={}
    for f in s.rglob("*.py"):versions.setdefault(sha(f),[]).append(str(f))
    cleanup=read(s/"cleanup-derived-figures.json") if (s/"cleanup-derived-figures.json").exists() else {"deleted":[]}
    allowed={(x["path"],x["sha256"]):x for x in cleanup["deleted"]}
    references=set()
    def add(k,h,kind):
        if not isinstance(k,str) or not isinstance(h,str) or len(h)!=64:return
        try:int(h,16)
        except ValueError:return
        f=Path(k)
        if not f.is_absolute():f=ROOT/f
        if f.is_relative_to(ROOT):references.add((str(f),h,kind))
    def walk(v):
        if isinstance(v,dict):
            for key,value in v.items():
                if key in ("source_sha256","artifact_sha256","protected_sha256","artifacts","inputs") and isinstance(value,dict):
                    for k,h in value.items():add(k,h,"source" if key in ("source_sha256","protected_sha256") else "artifact")
                if key=="queue_sha256" and "queue" in v:add(v["queue"],value,"artifact")
                walk(value)
            if "path" in v and "sha256" in v:add(v["path"],v["sha256"],"artifact")
        elif isinstance(v,list):
            for x in v:walk(x)
    receipts=[]
    for f in sorted(s.rglob("*.json")):
        if f==out or "evidence-audit" in f.name:continue
        v=read(f);walk(v)
        if f.parent==s and f.name.endswith("-execution.json"):
            assert v["exit_code"]==0,str(f)
            receipts.append(dict(path=str(f),exit_code=v["exit_code"],sha256=sha(f)))
    checked=[];archived=[];regenerated=[];bad=[]
    for path,h,kind in sorted(references):
        f=Path(path)
        if f.exists() and sha(f)==h:checked.append(dict(path=path,sha256=h,kind=kind))
        elif kind=="source" and h in versions:
            archived.append(dict(current_path=path,executed_sha256=h,exact_archives=versions[h]))
        elif (path,h) in allowed:
            replacement=allowed[(path,h)]["replacement"]
            if Path(replacement).is_file() and sha(replacement)==allowed[(path,h)]["replacement_sha256"]:regenerated.append(allowed[(path,h)])
            else:bad.append(dict(path=path,expected=h,reason="missing derivative replacement"))
        else:bad.append(dict(path=path,expected=h,reason="missing or hash drift"))
    assert not bad,json.dumps(bad)
    numerics=read(s/"numerics-01/report.json");old=Path(numerics["old_dense_gate"])
    assert read(old)["status"]=="failed" and numerics["old_dense_failure_retained"]
    assert numerics["status"]=="passed_independent_incremental_contract"
    joint=read(s/"joint-01/analysis/validation.json")
    assert joint["status"]=="passed_four_prototype_leave_one_out_groups"
    for case in (s/"c-fixture-01/cases/C_off",s/"c-fixture-01/cases/C_on",s/"c-fixture-02/cases/C_on",*(s/"joint-01/cases").iterdir()):
        assert (case/"numerical.npz").is_file() and sha(case/"numerical.npz")==read(case/"result.json")["numerical_sha256"]
    active=[]
    for line in subprocess.check_output(["ps","-eo","pid=,args="],text=True).splitlines():
        fields=line.strip().split(None,1)
        if len(fields)<2 or int(fields[0])==os.getpid():continue
        cmd=fields[1]
        if str(ROOT/"scripts") in cmd and any(x in cmd for x in ("ablation_joint_worker.py","ablation_fixture_worker.py","ablation_fixture_chunked_worker.py","run_ablation_research_jobs.py")):
            active.append(line.strip())
    assert not active,json.dumps(active)
    status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True)
    import numpy,matplotlib
    report=dict(status="passed_evidence_and_preservation_audit",utc=datetime.now(timezone.utc).isoformat(),
        head=head,protected_original_files=len(preserved),all_original_hashes_unchanged=True,
        genuine_success_receipts=len(receipts),receipt_index=receipts,
        verified_references=len(checked),checked=checked,archived_executed_source_versions=archived,
        regenerated_derivatives_with_cleanup_receipts=regenerated,old_dense_failure=dict(path=str(old),sha256=sha(old),status="failed_preserved"),
        new_incremental_reference=numerics["status"],actual_prototype_groups=4,retained_new_case_numerical_files=7,active_research_processes=active,
        formal_three_mechanism_completed=False,full_paper_benefits_ready=False,
        runtime=dict(python=platform.python_version(),executable=os.sys.executable,numpy=numpy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform()),
        git_status=status,source_sha256=sha(__file__))
    out.open("x").write(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k in ("status","head","protected_original_files","genuine_success_receipts","verified_references","retained_new_case_numerical_files","active_research_processes")}))
    return 0
if __name__=="__main__":raise SystemExit(main())
