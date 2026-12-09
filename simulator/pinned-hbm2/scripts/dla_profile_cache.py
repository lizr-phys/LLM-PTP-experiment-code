"""Verified on-disk extension of DlaModel's existing deterministic profile cache."""
import atexit,hashlib,json,os
from pathlib import Path
def digest(data):return hashlib.sha256(data).hexdigest()
def install(root,cache_dir,audit_path):
    from paise.dla_trace import DlaModel
    original=DlaModel.profile
    source={n:digest((root/n).read_bytes()) for n in
            ("src/paise/dla_trace.py","src/paise/layout.py","src/paise/layout_diagnostic.py","src/paise/hardware.py")}
    cache_dir=Path(cache_dir);cache_dir.mkdir(parents=True,exist_ok=True)
    audit=dict(hits=0,misses=0,source=source,files={},host_only_optimization=True,
               actual_PIM_execution_cached=False,all_simulated_costs_preserved=True)
    def profile(self,key,kernels):
        signature=dict(source=source,gpu=self.gpu,parameters=self.p,tick_hz=self.tick_hz,key=repr(key))
        canonical=json.dumps(signature,sort_keys=True,separators=(",",":")).encode()
        name=digest(canonical);path=cache_dir/(name+".json")
        if key not in self.profiles and path.exists():
            raw=path.read_bytes();record=json.loads(raw)
            if record["signature"]!=signature:raise ValueError("DLA cache signature mismatch")
            detail=record["detail"]
            expected=digest(json.dumps(detail,sort_keys=True,separators=(",",":")).encode())
            if expected!=record["detail_sha256"]:raise ValueError("DLA cache detail mismatch")
            self.profiles[key]=detail
            if len(self.profiles)>128:self.profiles.popitem(last=False)
            audit["hits"]+=1;audit["files"][name]=digest(raw)
        elif key not in self.profiles:
            detail=original(self,key,kernels)
            record=dict(signature=signature,detail=detail,
                detail_sha256=digest(json.dumps(detail,sort_keys=True,separators=(",",":")).encode()))
            raw=(json.dumps(record,sort_keys=True,separators=(",",":"))+"\n").encode()
            temp=path.with_suffix("."+str(os.getpid())+".tmp");temp.write_bytes(raw)
            if path.exists():
                if path.read_bytes()!=raw:raise ValueError("Non-deterministic DLA profile")
                temp.unlink()
            else:temp.replace(path)
            audit["misses"]+=1;audit["files"][name]=digest(raw)
        return original(self,key,kernels)
    DlaModel.profile=profile
    def finish():
        p=Path(audit_path);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(audit,indent=2)+"\n")
    atexit.register(finish)
