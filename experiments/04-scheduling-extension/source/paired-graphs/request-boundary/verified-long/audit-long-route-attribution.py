"""Reconcile the measured contribution of GPU, PIM and movement to long work."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
TICKS_PER_MS = 1_200_000_000


def load(path):
    return json.loads(path.read_text())


def gpt():
    job = HERE/"gpt-c512-r64"
    verifier = run_path(str(HERE/"audit-complete-gpt-r64-pairs.py"))
    price = load(job/"endpoint-priced-request.json")
    rows = []
    for i in range(2):
        code = job/f"case-{i}.exit"
        if not code.is_file() or code.read_text().strip() != "0":
            continue
        result,_ = verifier["verify"](i,price)
        old = Counter(result["prompt_ticks"])
        new = old.copy()
        d = job/f"input-{i+1}"
        for arm, counter in (("ema",old),("candidate",new)):
            for line in (d/f"{arm}-graph.jsonl").read_text().splitlines():
                counter.update(json.loads(line)["phases_ticks"])
        sampled = [(v["split_parts"], origin["path"], v["context"])
                   for origin in price["native_witnesses"] for v in load(job/origin["path"])["rows"]]
        dominant, native_source, native_context = max(sampled, key=lambda r:
            sum(t for k,t in r[0].items() if k not in ("gpu_compute","kv_update")))
        native = {k:v for k,v in dominant.items() if k not in ("gpu_compute","kv_update")}
        new.update({k:v*result["steps"]*result["layers"] for k,v in native.items()})
        new.update(layout_install=result["candidate_native_setup_ticks"],
                   cpu_control_pressure=result["candidate_control_tick_sensitivity"])
        assert (sum(old.values()),sum(new.values())) == (
            result["original_request_ticks"],result["candidate_request_ticks"])
        saving = {k: (old[k]-new[k])/TICKS_PER_MS for k in sorted(old.keys()|new.keys())}
        rows.append(dict(case=i+1,whole_request_gain=result["request_reduction"],
                         old_request_ms=sum(old.values())/TICKS_PER_MS,
                         new_request_ms=sum(new.values())/TICKS_PER_MS,
                         earned_ms_by_phase=saving, native_max_sample=native_source,
                         native_max_context=native_context,
                         allowable_extra_cost_ms_to_keep_five_percent=
                         (19*sum(old.values())-20*sum(new.values()))/(20*TICKS_PER_MS)))
    return rows


def llama():
    directory = HERE/"llama-c1024-r200-endpoints"
    rows = []
    for file in sorted(directory.glob("seed-*-context-*.json")):
        a = load(file)
        old,mixed = (a[k] for k in ("original","mixed"))
        seat = (1,2)
        assert (old["queries"],mixed["queries"]) == seat
        for arm in (old,mixed):
            assert sum(arm["timing"].values())==arm["attention_and_canonical_ticks"]
        phases = {k:(old["timing"].get(k,0)-mixed["timing"].get(k,0))/TICKS_PER_MS
                  for k in sorted(old["timing"].keys()|mixed["timing"].keys())}
        rows.append(dict(seed=a["seed"],context=a["context"],
                         original_attention_and_canonical_ms=old["attention_and_canonical_ticks"]/TICKS_PER_MS,
                         hybrid_attention_and_canonical_ms=mixed["attention_and_canonical_ticks"]/TICKS_PER_MS,
                         earned_ms_by_phase=phases,
                         raw_total_error_ticks=a["comparison"]))
    return rows


def main(out):
    g,l = gpt(),llama()
    result = dict(status="passed",gpt12_layer_request=g,llama_sampled_attention_segment=l,
                  scope="GPT complete numerical inputs with native timing replay and Llama isolated native endpoints")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)

