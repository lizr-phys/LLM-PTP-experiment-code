"""Algorithm 1 incentive with costs normalized to ns per logical FP16 element."""
from dataclasses import dataclass,asdict
from .paper import PaperCoefficients,algorithm1

@dataclass
class Decision:
    operator:str
    resource:str
    alpha:float
    beta:float
    gamma:float
    incentive_ticks:float
    physical_rows:int
    physical_cols:int
    resident_rows:int
    gpu_ticks:float
    pim_ticks:float
    init_ticks:float
    runtime_dla_ticks:float
    def as_dict(self):return asdict(self)

class StaticScheduler:
    def __init__(self,spec,hardware,input_length,batch):
        self.spec=spec;self.hw=hardware;self.input_length=input_length;self.batch=batch
        self.horizon=spec.max_sequence-input_length
    def decide(self,operator,layout,gpu_ticks,pim_ticks,load_ticks,
               source_bytes,runtime_dla_ticks=0):
        d=self.spec.layers;h=self.spec.heads if operator in ("attention_scores","attention_values") else 1
        area=layout.matrices*layout.rows*layout.cols
        factor=0.5 if h>1 else 1.0
        useful=area*factor
        physical=layout.physical_rows*layout.physical_cols
        # Backend time already includes idle-PU compute; beta accounts only for
        # the additional initialization zero-fill cost, avoiding double counting.
        prep=self.hw.pack_cost(layout,source_bytes).upper_ticks
        useful_prep=prep*min(1,area/physical)
        idle_prep=prep-useful_prep
        alpha=(gpu_ticks-pim_ticks)/(h*useful)
        beta=d*idle_prep/max(1,physical-useful)
        gamma=d*(load_ticks+useful_prep+self.horizon*runtime_dla_ticks)/useful
        # Use the source-anchored equation rather than a second implementation.
        # Geometry aggregates the batch/head matrices; alpha is normalized to
        # compensate for h. These shape-specific estimates are not author fits.
        evaluation=algorithm1(operator,layout.matrices*layout.rows,layout.cols,
            layout.physical_rows,layout.physical_cols,d,h,self.input_length,
            self.spec.max_sequence,PaperCoefficients(alpha,beta,gamma,
                "architectural GPU estimate + actual nonzero PIM profile"))
        u=evaluation["incentive"]
        return Decision(operator,"pim" if u>0 else "gpu",alpha,beta,gamma,u,
                        layout.physical_rows,layout.physical_cols,layout.span_rows,
                        gpu_ticks,pim_ticks,load_ticks+prep,runtime_dla_ticks)
    def allocate(self,decisions):
        # Reserve attention cache first; use remaining rows for profitable FCs.
        remaining=self.hw.pim["data_rows"]
        plan={i:{} for i in range(self.spec.layers)}
        for item in sorted(decisions,key=lambda d:(d.operator not in (
                "attention_scores","attention_values"),-d.incentive_ticks/max(1,d.resident_rows))):
            if item.resource!="pim":continue
            for layer in range(self.spec.layers):
                if remaining>=item.resident_rows:
                    plan[layer][item.operator]="pim";remaining-=item.resident_rows
        for layer in plan:
            for item in decisions:plan[layer].setdefault(item.operator,"gpu")
        return dict(horizon=self.horizon,plan=plan,allocated_rows=self.hw.pim["data_rows"]-remaining,
                    coefficients=[d.as_dict() for d in decisions],
                    algorithm="paper.py::algorithm1",calibrated_performance=False,
                    coefficient_basis="architectural GPU cost + nonzero PIM profiles; not author coefficients")
