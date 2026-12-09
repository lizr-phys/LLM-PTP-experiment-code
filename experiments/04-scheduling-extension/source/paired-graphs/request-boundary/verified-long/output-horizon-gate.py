"""Price one fixed physical route under early stopping and certified output floors."""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from runpy import run_path
from time import thread_time_ns

HERE = Path(__file__).resolve().parent
HZ = 1_200_000_000_000


def load(path):
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Curve:
    label: str
    old: tuple
    new: tuple
    prompt: int
    evidence: str

    @property
    def maximum(self):
        return len(self.old)-1


@dataclass(frozen=True)
class FloorGate:
    selected: tuple

    def dispatch(self, minimum):
        """minimum is certified by the request, zero when its length is unknown."""
        return self.selected[minimum] if 0 <= minimum < len(self.selected) else False


def suffix_pass(old, new, setup_lookup, limit):
    """Check every possible realized length from each floor to the same cap."""
    passed = [False]*len(old)
    viable = True
    for j in range(len(old)-1, -1, -1):
        valid = (new[j]+setup_lookup) <= old[j]*(1+limit)
        viable = viable and valid
        passed[j] = viable
    return tuple(passed)


def make_gate(old, new, setup_lookup, limit=.01):
    permitted = suffix_pass(old, new, setup_lookup, limit)
    return FloorGate(permitted if new[-1]+setup_lookup < old[-1] else
                     tuple(False for _ in old))


def measure(extra=1024, rounds=51):
    gate = FloorGate(tuple(i >= 16 for i in range(65)))
    floors = tuple(range(65))
    samples = []
    for index in range(rounds):
        control = 0
        begin = thread_time_ns()
        for i in range(extra):
            control += gate.dispatch(floors[(index+i) % len(floors)])
        samples.append((thread_time_ns()-begin+extra-1)//extra)
        assert 0 < control < extra
    return sorted(samples)[48]


def from_r32():
    work = run_path(str(HERE/"audit-native-fig7.py"))
    boundary = load(HERE/"request-boundary/request-boundary.json")
    summary = [(work["audit_gpt"], "gpt2_small", "B16 C480 R32",
                "Complete 12-layer native timing with archived matched GPT baseline",0),
               (work["audit_llama"], "llama2_7b", "B8 C1024 R32",
                "32-layer composition from independently matched Llama native timing",
                1_407_001_200)]
    curves = []
    for fn, model, name, scope, extra in summary:
        rows, _, _, old_setup, new_setup, control = fn()
        anchor = [r for r in boundary["observed_anchors"]
                  if r["model"]==model and "compact" not in r["source"]]
        assert len(rows)==32 and anchor
        prompt = anchor[0]["shared_prompt_ticks"]
        old = [sum(old_setup.values())]+[r["ema_total_ticks"] for r in rows]
        new = [sum(new_setup.values())+control]+[r["candidate_total_ticks"] for r in rows]
        curves.append(Curve(name,tuple(old),tuple(t+extra for t in new),prompt,scope))
    return curves


def from_r64():
    src = HERE/"gpt-c512-r64"
    exits = [i for i in (0,1) if (src/f"case-{i}.exit").is_file() and
             (src/f"case-{i}.exit").read_text().strip()=="0"]
    if not exits:
        raise ValueError("A complete GPT-2 R64 numerical pair is required")
    verifier = run_path(str(HERE/"audit-complete-gpt-r64-pairs.py"))
    pricing = load(src/"endpoint-priced-request.json")
    curves = []
    for i in exits:
        d = src/f"input-{i+1}"
        r,_ = verifier["verify"](i,pricing)
        native_each = r["candidate_native_replay_ticks"]//64
        old = [0]
        new = [r["candidate_native_setup_ticks"]+r["candidate_control_tick_sensitivity"]]
        for k in range(64):
            if k == 0:
                a,b = [[json.loads(line) for line in (d/f"{arm}-graph.jsonl").read_text().splitlines()]
                       for arm in ("ema","candidate")]
            old.append(old[-1]+sum(a[k]["phases_ticks"].values()))
            new.append(new[-1]+sum(b[k]["phases_ticks"].values())+native_each)
        prompt = sum(r["prompt_ticks"].values())
        assert (old[-1]+prompt,new[-1]+prompt)==(r["original_request_ticks"],r["candidate_request_ticks"])
        curves.append(Curve(f"B16 C512 R64 input {i+1}",tuple(old),tuple(new),prompt,
                            "Full pretrained GPT numerical graph; sampled native PIM timing envelope"))
    return curves


def first(flags):
    return next((i for i, flag in enumerate(flags) if flag),None)


def summarize(curve, prompt, lookup):
    old = tuple(v+prompt for v in curve.old)
    new = tuple(v+prompt for v in curve.new)
    assert all(b>a for a,b in zip(old,old[1:]))
    assert all(b>a for a,b in zip(new,new[1:]))
    gate = make_gate(old,new,lookup)
    rows=[]
    for floor in range(curve.maximum+1):
        permitted = gate.dispatch(floor)
        paced = new if permitted else old
        valid = [paced[j]+lookup <= old[j]*1.01
                 for j in range(max(1,floor),curve.maximum+1)]
        if not all(valid):
            raise ValueError(f"Horizon gate exceeded 1% for {curve.label} floor={floor}")
        rows.append(dict(floor=floor, uses_compiled_route=permitted,
                         worst_loss_over_completed_positions=max(
                             100*((paced[j]+lookup)/old[j]-1)
                             for j in range(max(1,floor),curve.maximum+1))))
    return dict(cap=curve.maximum,
                minimum_certified_floor_to_activate=first(gate.selected),
                minimum_floor_break_even=first(suffix_pass(old,new,lookup,0)),
                minimum_floor_guaranteeing_five_percent_in_trace=first(suffix_pass(old,new,lookup,-.05)),
                candidate_loss_pct_if_stops_after_one=100*((new[1]+lookup)/old[1]-1),
                candidate_gain_pct_at_cap=100*(1-(new[-1]+lookup)/old[-1]),
                maximum_only_route=gate.dispatch(0),
                pre_output_zero_baseline_has_no_percentage=not bool(old[0]),
                worst_admitted_risk_pct=max(x["worst_loss_over_completed_positions"] for x in rows),
                floor_choices=rows)


def main(out):
    ns = measure()
    ticks = round(ns*HZ/1e9)
    curves = from_r32()+from_r64()
    reports = [dict(shape=c.label, evidence=c.evidence,
                    decode=summarize(c,0,ticks), whole_request=summarize(c,c.prompt,ticks))
               for c in curves]
    result = dict(status="passed", lookup_cpu_ns_p95_per_dispatch=ns,
                  scopes="One fixed route and fixed batch; every common early-stop position is checked",
                  results=reports)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    for r in reports:
        print(r["shape"])
        for mode in ("decode","whole_request"):
            print(mode,{k:v for k,v in r[mode].items() if k!="floor_choices"})


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)

