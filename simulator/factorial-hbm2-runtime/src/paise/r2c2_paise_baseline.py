"""PAISE Algorithm1 baseline on the same resident-KV attention fragment."""
import csv,json,math
from pathlib import Path
from types import SimpleNamespace
from . import r2c2_closedloop as original
from . import r2c2_epsilon as epsilon
from .scheduler import StaticScheduler
from .statistics import Statistics
from .model import SPECS
from .layout import Layout,ColumnSequentialLayout

def run(argv):
    import argparse
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--paper-kind",choices=("static","as_av"),required=True)
    known,rest=parser.parse_known_args(argv)
    def arg(name):return rest[rest.index("--"+name)+1]
    out=Path(arg("output"));reference=Path(arg("reference"));bias=float(arg("bias"));R=int(arg("samples"))
    cal=json.loads(reference.read_text())
    with (reference.parent/"observations.csv").open() as f:reference_rows=list(csv.DictReader(f))
    Parent=original.AttentionBlock
    class PaperBlock(Parent):
        def __init__(self,root,fixture,hw,batch,context,capacity):
            captured=[];record=Statistics.record
            def tap(stats,*a,**kw):
                event=record(stats,*a,**kw)
                if event["phase"]=="initialization":captured.append(dict(event))
                return event
            Statistics.record=tap
            try:super().__init__(root,fixture,hw,batch,context,capacity)
            finally:Statistics.record=record
            if sum(x["duration_ticks"] for x in captured)!=self.init_ticks:raise ValueError("initialization event sum")
            self.paper={};start=self.backend.now()
            for horizon in sorted(set([R,capacity-context])):
                if horizon<=0:continue
                spec=SimpleNamespace(layers=SPECS["gpt2_small"].layers,heads=12,max_sequence=context+horizon)
                scheduler=StaticScheduler(spec,hw,context,batch)
                decisions=[];inputs=[]
                for op,name in original.NAMES.items():
                    layout=Layout(batch*12,capacity,64,hw.pim["channels"],4) if op=="AS" else ColumnSequentialLayout(batch*12,64,capacity,hw.pim["channels"],1)
                    live=self.ex.layouts[(0,name)]
                    if (layout.physical_rows,layout.physical_cols)!=(live.physical_rows,live.physical_cols):raise ValueError("planner layout differs")
                    gpu=self.gpu_cost(op,context).upper_ticks
                    full_prediction=(1+bias)*super().prediction_base(op,context,cal)
                    data=[x for x in reference_rows if x["operator"]==op]
                    runtime_dla=sum(int(x["dla_ticks"]) for x in data)/len(data)
                    service=full_prediction-runtime_dla
                    if service<=0:raise ValueError("invalid full-cost predictor split")
                    load=sum(x["duration_ticks"] for x in captured if x["name"].startswith(name+".initial_store"))
                    source=(context-1)*batch*12*64*2
                    decision=scheduler.decide(name,layout,gpu,service,load,source,runtime_dla)
                    # Independent normalized-cost identity for source Algorithm1.
                    expected=spec.layers*(horizon*(gpu-full_prediction)-decision.init_ticks)
                    if abs(expected-decision.incentive_ticks)>max(1e-5,abs(expected)*1e-12):raise ValueError("paper equation cost normalization")
                    decisions.append(decision)
                    inputs.append(dict(operator=op,full_PIM_prediction_ticks=full_prediction,independent_full_PIM_mean_ticks=cal["means_ticks"][op],
                        architectural_gpu_ticks=gpu,service_prediction_ticks=service,runtime_DLA_ticks=runtime_dla,
                        measured_initial_store_ticks=load,initial_pack_estimate_ticks=decision.init_ticks-load,
                        initialization_event_ticks=sum(x["duration_ticks"] for x in captured if x["name"].startswith(name+".")),
                        source_bytes=source,controlled_full_prediction_bias=bias))
                allocation=scheduler.allocate(decisions)
                self.paper[str(horizon)]=dict(input_length=context,max_sequence=context+horizon,
                    physical_capacity=capacity,logical_horizon=horizon,layer_count=spec.layers,
                    allocation=allocation,inputs=inputs,
                    normalized_identity="u/d=H*(G-full_PIM_prediction)-(initial_store+initial_pack)")
            if self.backend.now()!=start:raise ValueError("planner unexpectedly advanced device time")
            self.chosen={op:self.paper[str(R)]["allocation"]["plan"][0][name] for op,name in original.NAMES.items()}
            if known.paper_kind=="as_av":self.chosen={op:"pim" for op in original.OPS}
            out.mkdir(parents=True,exist_ok=True)
            (out/"paper-decisions.json").write_text(json.dumps(dict(kind=known.paper_kind,decisions_by_horizon=self.paper,
                actual_resources=self.chosen,initialization_events=captured,planning_hardware_time_modeled=False,
                formula_source="PAISE HPCA2025 Algorithm1 lines22/24; src/paise/paper.py and scheduler.py",
                coefficient_source="same controlled full-cost predictor as epsilon trial; independent actual PIM+DLA data and architectural GPU cost; measured setup store",
                original_author_coefficients_available=False,
                common_resident_KV_and_warmup=True,
                scope="scheduler-only fixed-context layer0 fragment; not original full-system performance reproduction",
                gamma_runtime_already_in_full_prediction=True,
                profile_KV_maintenance_not_added_to_incremental_score_because_it_is_common_to_every_policy=True,
                paper_as_av_is_Fig15_explicit_arm_not_Algorithm1=True if known.paper_kind=="as_av" else False),indent=2)+"\n")
        def step(self,index,s,resources):
            if index>0:resources=dict(self.chosen)
            return super().step(index,s,resources)
    original.AttentionBlock=PaperBlock
    try:epsilon.run(rest)
    finally:original.AttentionBlock=Parent
    path=out/"result.json";raw=path.read_bytes();(out/"runtime-result-before-policy-label.json").write_bytes(raw)
    report=json.loads(raw)
    report.update(policy="paise_paper_static" if known.paper_kind=="static" else "paise_paper_as_av",
        baseline_kind=known.paper_kind,actual_algorithm1_used=known.paper_kind=="static",
        setup_and_KV_residency_matched_to_epsilon=True,
        coefficient_calibrated_to_original_devices=False,
        original_unmodified_runtime_result="runtime-result-before-policy-label.json")
    path.write_text(json.dumps(report,indent=2)+"\n")
    print("PAISE_BASELINE_FINISHED",known.paper_kind,report["resources"],report["total_ticks"],flush=True)
