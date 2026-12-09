"""Summarize physically dispatched arms on a matched fixture."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from evaluate import rows_at, save_csv


def audit(folder, input_dirs=None):
    names=("paper_ema","gate_shared")
    inputs=dict.fromkeys(names, folder) if input_dirs is None else input_dirs
    runs={name:json.loads((inputs[name]/f"{name}.json").read_text()) for name in names}
    raw={name:rows_at(inputs[name]/f"{name}.csv") for name in names}
    if input_dirs is not None:
        folder.mkdir(exist_ok=False)
    for key in ("input_sha256","steps","layers","batch","context","capacity","tick_hz"):
        if runs[names[0]][key]!=runs[names[1]][key]:
            raise ValueError(f"Arms do not match {key}")
    r0,r1=(runs[k] for k in names)
    a0,a1=(raw[k] for k in names)
    details=[]
    ns_factor=1e9/r0["tick_hz"]
    for off,on in zip(a0,a1,strict=True):
        key=(off["layer"],off["step"],off["operator"])
        if key!=(on["layer"],on["step"],on["operator"]):
            raise ValueError("Unpaired work")
        details.append(dict(layer=key[0],step=key[1],op=key[2],probe=on["probe"],
                            candidate_device=on["device"],
                            baseline_ns=off["actual_ticks"]*ns_factor,
                            candidate_ns=on["actual_ticks"]*ns_factor,
                            saved_device_ns=(off["actual_ticks"]-on["actual_ticks"])*ns_factor,
                            saved_shared_ns=(off["common_ticks"]-on["common_ticks"])*ns_factor,
                            delta_control_ns=on["control_ns"]-off["control_ns"],
                            candidate_dla_ns=on["dla"]*ns_factor,
                            candidate_sync_ns=on["sync"]*ns_factor,
                            candidate_pim_compute_ns=on["pim_compute"]*ns_factor,
                            candidate_transfer_ns=on["transfer"]*ns_factor))
    arms=[]
    for name in names:
        result=runs[name]
        table=raw[name]
        arm=dict(policy=name,steps=result["steps"],layers=result["layers"],
                 device_ns=result["device_ticks"]*ns_factor,
                 init_ns=sum(result["initialization"].values())*ns_factor,
                 warmup_ns=result["warmup_ticks"]*ns_factor,
                 cpu_setup_ns=result["control_setup_ns"],
                 cpu_dispatch_ns=sum(row["control_ns"] for row in table),
                 forced_pim_samples=sum(row["probe"] for row in table),
                 as_pim=sum(row["operator"]=="AS" and row["device"]=="pim" for row in table),
                 av_pim=sum(row["operator"]=="AV" and row["device"]=="pim" for row in table),
                 common_ns=sum(row["common_ticks"] for row in table)*ns_factor,
                 input_sha256=result["input_sha256"])
        arm["device_plus_cpu_ns"]=arm["device_ns"]+arm["cpu_setup_ns"]+arm["cpu_dispatch_ns"]
        arm["device_cold_plus_cpu_ns"]=arm["device_plus_cpu_ns"]+arm["init_ns"]+arm["warmup_ns"]
        arm["cpu_dispatch_median_ns"]=median(row["control_ns"] for row in table)
        if result["device_ticks"]!=sum(row["actual_ticks"]+row["common_ticks"] for row in table):
            raise ValueError("Ledger did not close")
        arms.append(arm)
    samples=[entry for entry in r1["samples"] if "sample_ticks" in entry and entry["default"]=="gpu"]
    if len(samples)!=arms[1]["forced_pim_samples"]:
        raise ValueError("Unexpected paid observation count")
    by_layer=defaultdict(list)
    for row in details:
        by_layer[row["layer"]].append(row)
    per_layer=[dict(layer=key,first_probe_ns=sum(row["saved_device_ns"] for row in rows if row["probe"]),
                    subsequent_ns=sum(row["saved_device_ns"] for row in rows if not row["probe"]),
                    total_ns=sum(row["saved_device_ns"]+row["saved_shared_ns"] for row in rows))
               for key,rows in sorted(by_layer.items())]
    comparison=dict(case=folder.name,arms=arms,device_saved_ns=arms[0]["device_ns"]-arms[1]["device_ns"],
                    system_serial_saved_ns=arms[0]["device_plus_cpu_ns"]-arms[1]["device_plus_cpu_ns"],
                    shared_delta_ns=arms[0]["common_ns"]-arms[1]["common_ns"],
                    prediction_net_sum_ns=sum(x["predicted_net_ticks"] for x in samples)*ns_factor,
                    prediction_net_median_ns=(median(x["predicted_net_ticks"] for x in samples)*ns_factor
                                              if samples else 0),
                    forced_trial_actual_net_ns=sum(r["saved_device_ns"] for r in details if r["probe"]),
                    downstream_as_saved_ns=sum(r["saved_device_ns"] for r in details if r["op"]=="AS" and not r["probe"]))
    save_csv(folder/"paired-calls.csv",details)
    save_csv(folder/"paired-layers.csv",per_layer)
    (folder/"comparison.json").write_text(json.dumps(comparison,indent=2)+"\n")
    print(json.dumps(comparison))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
