import csv,json
from pathlib import Path
here=Path.cwd()
r=json.loads((here/"gpt-full-paired-verified.json").read_text())
if not r["compact_AS_both_clear_5pct"] or r["status"]!="passed":
    raise ValueError("Need both complete verified GPT-2 native pairs")
raw=here/"gpt-native"
prior=here.parent/"scheduling-scale-20261122-3B8ksf/gpt-b16-full"
native=json.loads((raw/"result.json").read_text())
setup=json.loads((raw/"initialization.json").read_text())
hz=1_200_000_000_000
with (prior/"paper-ema/tokens.csv").open(newline="") as baseline:
    old_rows=list(csv.DictReader(baseline))
actual=[json.loads(line) for line in (raw/"steps.jsonl").read_text().splitlines()]
if len(actual)!=32 or len(old_rows)!=32:
    raise ValueError("Use all fully completed native steps")
points=[]
old_t=0
new_t=setup["native_ticks"]+round(setup["host_admission_ns"]*hz/1e9)
for i,(old,new) in enumerate(zip(old_rows,actual,strict=True),1):
    old_t+=int(old["duration_ticks"])
    new_t+=new["ticks"]
    points.append(dict(output_steps=i,batch=16,context_end=479+i,
                       original_ms=old_t*1e3/hz,dual_prefix_ms=new_t*1e3/hz,
                       relative_latency_reduction=1-new_t/old_t,
                       latency_room_for_probes_with_5pct_target_ms=(.95*old_t-new_t)*1e3/hz))
if abs(points[-1]["dual_prefix_ms"]-native["candidate_total_with_control_ms"])>1e-12:
    raise ValueError("Truncation did not reproduce the complete cold total")
with Path("gpt-native-dual-payback.csv").open("x",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(points[0]))
    w.writeheader()
    w.writerows(points)
compact=r["same_compact_AS_two_independent_inputs"][0]["candidate_total_with_control_ms"]
summary=dict(status="passed",scope="Measured R32 native run truncated at equivalent completed prefixes; same setup/control charged once",
             first_break_even_step=next(x["output_steps"] for x in points if x["relative_latency_reduction"]>=0),
             first_step_at_least_5pct=next(x["output_steps"] for x in points if x["relative_latency_reduction"]>=.05),
             at_R32=points[-1],same_input_compact_AS_total_ms=compact,
             true_dual_prefix_relative_reduction_vs_compact_AS=1-points[-1]["dual_prefix_ms"]/compact)
with Path("gpt-native-dual-payback.json").open("x") as f:
    json.dump(summary,f,indent=2)
    f.write("\n")
print(json.dumps(summary,indent=2))
