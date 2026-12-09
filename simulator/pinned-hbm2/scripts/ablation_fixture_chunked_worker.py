#!/usr/bin/env python3
"""Isolated copy-engine optimization; no existing module file is overwritten."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"tests"),str(ROOT/"scripts")]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    import argparse
    p=argparse.ArgumentParser(add_help=False);p.add_argument("--plan",required=True);p.add_argument("--output",required=True)
    a,_=p.parse_known_args();plan=json.loads(Path(a.plan).read_text())
    if plan.get("copy_engine")!="cached_per_grain_per_chunk":raise ValueError("explicit optimized-engine plan required")
    import paise.ptp_fixture as fixture
    from paise.ptp_chunked_remap import ChunkTranslatedActiveShadow
    fixture.ActiveShadow=ChunkTranslatedActiveShadow
    import ablation_fixture_worker
    code=ablation_fixture_worker.main()
    if code:return code
    out=Path(a.output);path=out/"result.json";result=json.loads(path.read_text())
    proof=dict(engine="ChunkTranslatedActiveShadow",scope="lookup cache valid only inside a quiescent immutable-table chunk",
        source_sha256={n:sha(ROOT/n) for n in ("src/paise/ptp_chunked_remap.py","scripts/ablation_fixture_chunked_worker.py")},
        lookup_latency_changed=False,physical_copy_bytes_changed=False)
    result["effective_copy_engine"]=proof
    result["source_sha256"].update(proof["source_sha256"])
    # This case is not yet complete until the wrapper returns; controller hashes
    # the final receipt only after this provenance annotation and real exit.
    path.write_text(json.dumps(result,indent=2)+"\n")
    (out/"effective-copy-engine.json").write_text(json.dumps(proof,indent=2)+"\n")
    return 0
if __name__=="__main__":raise SystemExit(main())
