"""Algorithm1 for already resident KV: setup is sunk, actual setup time is retained."""
import json
from pathlib import Path
from types import SimpleNamespace
from . import r2c2_matched as matched

def run(argv):
    parent=matched.paper_plans
    def resident(block,hw,cal,reference_rows,bias,horizons,initialization_events):
        proxy=SimpleNamespace(pim=hw.pim,pack_cost=lambda *a:SimpleNamespace(upper_ticks=0))
        plans=parent(block,proxy,cal,reference_rows,bias,horizons,[])
        for item in plans.values():
            item['initialization_is_sunk_for_shared_resident_KV']=True
            item['coefficient_scope']='resident Algorithm1: same full-cost prior, zero incremental setup, actual shared initialization retained in total'
        return plans
    matched.paper_plans=resident
    try:matched.run(argv)
    finally:matched.paper_plans=parent
    out=Path(argv[argv.index('--output')+1]);p=out/'result.json';raw=p.read_bytes()
    (out/'runtime-result-before-policy-label.json').write_bytes(raw)
    result=json.loads(raw);result['policy']='paise_resident_static'
    result['initialization_is_sunk_in_placement_score']=True
    result['actual_initialization_time_retained']=True
    p.write_text(json.dumps(result,indent=2)+'\n')
