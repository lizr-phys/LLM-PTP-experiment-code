"""Check that the prefix/whole bound pays all resident work and fits actual rows."""
from itertools import product
from pathlib import Path
from runpy import run_path

m=run_path(str(Path(__file__).with_name("evaluate-guarded-menu.py")))
from guarded_cost import prefix_saving, schedule_bound, whole_saving
from guarded_dispatch import LEGACY, dispatch, evaluate_menu


def exhaustive(options,layers,limit):
    assignments=[[(0,0),*tiers] for tiers in options for _ in range(layers)]
    valid=[]
    for combo in product(*assignments):
        used=sum(x[0] for x in combo)
        if used<=limit:
            valid.append((sum(x[1] for x in combo),-used))
    benefit,negative_rows=max(valid)
    return benefit,-negative_rows


def main():
    # Whole operation cannot skip the mirror at the middle GPU-only step.
    assert whole_saving((12,2,12),5,1,1,3)==10
    assert whole_saving((12,2,12),5,1,1,1)==5
    assert whole_saving((12,2,12),5,1,1,0)==0
    assert whole_saving((12,2,12),5,1,100,3)==0
    assert prefix_saving((12,2,12),(5,5,5),1)==13
    options=([(2,9),(3,12)],[(3,10),(4,15)])
    for cap in range(12):
        for layers in (1,2,3):
            assert schedule_bound(options,layers,cap)==exhaustive(options,layers,cap)
    planner=m["load_planner"]()
    hw=m["Hardware"](m["HARDWARE"])
    hw.dla_model=None
    target=("llama2_7b",8,1024)
    prior=next(train for shape,train,_ in m["gather"]("llama") if shape==target)
    short=evaluate_menu(planner,hw,target,prior,2)[0]
    long=evaluate_menu(planner,hw,target,prior,32)[0]
    assert (short.as_mode,short.av_mode)==("gpu","gpu")
    assert (long.as_mode,long.av_mode,long.as_layers,long.av_layers)==("prefix","prefix",32,32)
    assert dispatch({(target,32):long},target,None) is LEGACY
    assert dispatch({(target,32):long},target,32) is long
    print("PASSED: 36 brute-force row-bound comparisons; mirror, capacity, and unknown-horizon invariants.")
    print("PASSED: held-out target nominal R2 chooses GPU, R32 keeps the original dual-prefix plan.")


if __name__=="__main__":
    main()

