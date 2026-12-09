"""Source-anchored PAISE definitions, separate from uncalibrated cost estimates.

Algorithm 1: user supplied HPCA2025 PDF page6 (printed1712).
Fig13/TableV: PDF pages9/10 (printed1715/1716).
Exact formula evaluation does not provide missing empirical coefficients.
"""
from dataclasses import dataclass
import math

PAPER_POLICIES=("auto","as_only","as_av")

@dataclass(frozen=True)
class PaperCoefficients:
    alpha:float
    beta:float
    gamma:float
    provenance:str
    def __post_init__(self):
        if not self.provenance.strip():
            raise ValueError("Coefficient provenance is required")
        if not all(math.isfinite(v) for v in (self.alpha,self.beta,self.gamma)):
            raise ValueError("Nonfinite paper coefficient")
        if min(self.beta,self.gamma)<0:
            raise ValueError("Overhead coefficients must be nonnegative")

def algorithm1(operator,n,m,activated_n,activated_m,layers,heads,
               input_length,max_sequence,coefficients):
    """Literal lines11/22/24; caller supplies alpha_k (FC) or alpha_1 (AS/AV).

    n,m are per-matrix DLA dimensions. Batch influence belongs to alpha_k and
    the DLA geometry, not an undocumented extra multiplier in this equation.
    """
    if operator not in ("qkv","projection","ffn_up","ffn_down","ffn_gate",
                        "attention_scores","attention_values"):
        raise ValueError("Unknown operator")
    geometry=(n,m,activated_n,activated_m,layers,heads,max_sequence)
    if any(not isinstance(v,int) or v<=0 for v in geometry):
        raise ValueError("Positive integer geometry required")
    if not 0<=input_length<=max_sequence:
        raise ValueError("Invalid generation horizon")
    logical=n*m
    activated=activated_n*activated_m
    if activated<logical:
        raise ValueError("Activated area is smaller than logical area")
    attention=operator.startswith("attention")
    useful=logical/2 if attention else logical
    repeat=(max_sequence-input_length)*layers*(heads if attention else 1)
    benefit=coefficients.alpha*repeat*useful
    movement=coefficients.gamma*useful
    idle=coefficients.beta*(activated-useful)
    incentive=benefit-movement-idle
    return dict(resource="pim" if incentive>0 else "gpu",
                incentive=incentive,benefit=benefit,movement=movement,idle=idle,
                source_line=22 if attention else 11,
                coefficient_provenance=coefficients.provenance,
                calibrated_performance=False)

def attention_experiment_plan(spec,hardware,layouts,policy):
    """Explicit Fig15 experimental arm, not a fabricated Algorithm1 prediction."""
    if policy not in ("as_only","as_av"):
        raise ValueError("An explicit attention experiment arm is required")
    selected={"attention_scores"}
    if policy=="as_av":selected.add("attention_values")
    per_layer=sum(layouts[name].span_rows for name in selected)
    used=per_layer*spec.layers
    if used>hardware.pim["data_rows"]:
        raise ValueError("Paper attention arm exceeds actual backend row capacity")
    plan={i:{name:"pim" if name in selected else "gpu" for name in layouts}
          for i in range(spec.layers)}
    return dict(policy=policy,plan=plan,allocated_rows=used,
                coefficient_basis="Explicit Fig15 AS-only/AS+AV arm; not inferred coefficients",
                paper_method_comparison=True,paper_hardware_matched=False,
                layout_groups={name:layouts[name].group for name in selected},
                layout_kinds={name:type(layouts[name]).__name__ for name in selected})

def aquabolt_address(channel,rank,bank,row,column,offset=0):
    """Encode the physical bit fields drawn in Fig13; reference decoder only.

    The default diagnostic backend uses Scheme8; the separate clock/mapping
    configuration selects the native Scheme9 implementation. This reference
    function is not itself a DRAM backend mapper.
    """
    fields=((channel,64),(rank,2),(bank,16),(row,16384),(column,32),(offset,32))
    if any(not isinstance(v,int) or not 0<=v<limit for v,limit in fields):
        raise ValueError("Aquabolt field outside Fig13/TableV width")
    return ((rank<<34)|(row<<20)|((column>>2)<<17)|
            (((bank>>1)&1)<<16)|((bank>>2)<<14)|((bank&1)<<13)|
            ((channel>>1)<<8)|(((column>>1)&1)<<7)|
            ((channel&1)<<6)|((column&1)<<5)|offset)

def decode_aquabolt(address):
    if not isinstance(address,int) or not 0<=address<1<<35:
        raise ValueError("Expected 35-bit Aquabolt address")
    return dict(channel=(((address>>8)&31)<<1)|((address>>6)&1),
                rank=(address>>34)&1,
                bank=(((address>>14)&3)<<2)|(((address>>16)&1)<<1)|((address>>13)&1),
                row=(address>>20)&16383,
                column=(((address>>17)&7)<<2)|(((address>>7)&1)<<1)|((address>>5)&1),
                offset=address&31)
