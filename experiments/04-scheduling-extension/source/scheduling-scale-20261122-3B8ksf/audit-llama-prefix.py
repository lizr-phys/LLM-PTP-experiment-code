"""Use the large Llama native prefix probes to replace its forecast PIM components."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

from admission import HARDWARE, Hardware, NAMES, SPECS, gpu_common, paise_reference, read_profiles


def module():
    spec=importlib.util.spec_from_file_location("llama_dual_verification",Path(__file__).with_name("choose-dual-prefix.py"))
    if spec is None or spec.loader is None:
        raise ValueError("Required policy model is unavailable")
    handle=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=handle
    spec.loader.exec_module(handle)
    return handle


def main():
    study=Path(__file__).parent
    measured=json.loads((study/"frozen-kv-b8-c1024.json").read_text())
    if measured["status"]!="passed" or measured["pim_checks"]!=6:
        raise ValueError("Prefix timing has no matched numerical test")
    name,batch,context=(measured[x] for x in ("model","batch","initial_context"))
    spec=SPECS[name]
    initial=read_profiles(study/"native-llama")[(name,batch,context)]
    validated=read_profiles(study/"native-llama-holdout")[(name,batch,context)]
    if initial.keys()!=validated.keys():
        raise ValueError("Missing held-out device capacity")
    if any(initial[k]["seed"]==validated[k]["seed"] for k in initial):
        raise ValueError("Holdout repeats the prior inputs")
    hw=Hardware(HARDWARE)
    hw.dla_model=None
    mod=module()
    wide=max(initial)
    reference,_=paise_reference(initial[wide],hw,spec,batch,context,wide)
    memory=sum(validated[measured["capacity"]][op].rows for op in NAMES)*spec.layers
    if memory>hw.pim["data_rows"]:
        raise ValueError("The dual-prefix placement exceeds the installed rows")
    receipts=[]
    commonkv=measured["rows"][0]["canonical_kv_ticks"]
    for row in measured["rows"]:
        s,t=row["context"],row["tail"]
        if row["canonical_kv_ticks"]!=commonkv or s!=measured["read_only_prefix"]+t:
            raise ValueError("Incompatible prefix work")
        if sum(row["split_parts"].values())!=row["serial_split_ticks"]:
            raise ValueError("The native source path is missing a component")
        extra=sum(mod.tail_cost(hw,spec,batch,s,t,op) for op in NAMES)
        receipts.append(row["serial_split_ticks"]-commonkv-extra)

    stats=[]
    ledger=[]
    for r in (32,64,100):
        common=0
        original=0
        candidate=0
        for step in range(r):
            s=context+step
            shared=gpu_common(hw,spec,batch,s,commonkv)
            common+=shared
            if r==32:
                ledger.append(dict(step=step,layer=-1,operator="common_full_graph",
                                   original_ticks=shared,candidate_ticks=shared))
            cost_by_op = dict(AS=mod.prefix.gpu_scores(hw,spec,batch,s).upper_ticks,
                               AV=mod.prefix.gpu_values(hw,spec,batch,s).upper_ticks)
            split=sum(mod.tail_cost(hw,spec,batch,s,step+1,op) for op in NAMES)+max(receipts)
            for layer in range(spec.layers):
                whole=0
                for op,count in zip(NAMES,reference.counts,strict=True):
                    path=validated[wide][op]
                    whole+=path.pim+path.mirror if layer<count else cost_by_op[op]
                original+=whole
                candidate+=split
                if r==32:
                    ledger.append(dict(step=step,layer=layer,operator="attention_pair",
                                       original_ticks=whole,candidate_ticks=split))
        orig=common+original
        new=common+candidate
        init_old=sum(validated[wide][op].setup*n for op,n in zip(NAMES,reference.counts,strict=True))
        init_new=spec.layers*measured["initialization_ticks"]
        comparator=mod.select(hw,spec,batch,context,initial,r,True,())
        tuned=mod.estimate(hw,spec,batch,context,r,comparator,validated,True)
        stats.append(dict(tokens=r,work_output_tokens=r*batch,pim_plane_rows=memory,
                          warm_ratio=orig/new,cold_ratio=(orig+init_old)/(new+init_new),
                          ratio_vs_tuned_whole_with_setup=tuned/(new+init_new),
                          reference_cold_ms=(orig+init_old)/hw.tick_hz*1e3,
                          candidate_cold_ms=(new+init_new)/hw.tick_hz*1e3))
    ns_tick=1e9/hw.tick_hz
    with (study/"llama-prefix-all-layer-ledger.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    print(json.dumps(dict(status="passed",
                          scope="Native representative PIM plus serial full graph replay at all 32 layers",
                          measured_prefix_service_ns=[x*ns_tick for x in receipts],
                          original_pim_layers=reference.counts,results=stats),indent=2))


if __name__=="__main__":
    main()
