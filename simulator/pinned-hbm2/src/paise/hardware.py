"""Physically dimensioned resource model; empirical MI100 error is unknown."""
from dataclasses import dataclass,asdict
import json,math
from pathlib import Path

@dataclass
class Cost:
    read_bytes: int
    write_bytes: int
    vector_instructions: int
    compute_ticks: int
    memory_ticks: int
    descriptor_ticks: int
    lower_ticks: int
    upper_ticks: int
    trace: dict = None
    def as_dict(self):
        result=asdict(self)
        detail=result.pop("trace")
        if detail is not None:
            result["gpu_trace_json"]=json.dumps(detail,sort_keys=True)
            for key in ("gpu_cycles","waves","coalesced_read_sectors","coalesced_write_sectors",
                        "hbm_read_bytes","hbm_write_bytes","l2_read_hits","mshr_merges"):
                result["gpu_trace_"+key]=detail.get(key,0)
            result["gpu_trace_model"]=detail["model"]
        return result

class Hardware:
    def __init__(self,path):
        self.path=Path(path)
        self.data=json.loads(self.path.read_text())
        self.gpu=self.data["gpu"];self.pim=self.data["pim"]
        p=self.pim;g=self.gpu
        assert p["channels"]>0 and p["channels"]&(p["channels"]-1)==0
        assert p["ranks"]==1 and p["banks_per_channel"]==16 and p["burst_bytes"]==32
        assert p["mapping"] in ("Scheme8","Scheme9") and isinstance(p["cycle_ticks"],int) and p["cycle_ticks"]>0
        assert p["memory_mib"]==p["channels"]*512 and p["total_ranks"]==2
        assert p["data_rows"]==8192
        self.tick_hz=self.data["tick_hz"]
        assert isinstance(self.tick_hz,int) and self.tick_hz>0 and self.tick_hz%10**9==0
        assert self.tick_hz%p["cycle_ticks"]==0
        self.gpu_hz=g["clock_mhz"]*10**6
        self.bus_roof_GBs=p["channels"]*32/(2*self.pim_cycle_ns)
        for k in ("memory_bandwidth_GBs","gpu_pim_bandwidth_GBs"):
            assert 0<g[k]<=self.bus_roof_GBs
        root=self.path.parents[2]
        def ini(path):
            values={}
            for line in path.read_text().splitlines():
                line=line.split(";")[0].strip()
                if "=" in line:
                    key,value=line.split("=",1);values[key.strip()]=value.strip()
            return values
        dev=ini(root/p["device_ini"]);system=ini(root/p["system_ini"])
        assert int(system["NUM_CHANS"])==p["channels"]
        assert int(system["JEDEC_DATA_BUS_BITS"])*int(dev["BL"])//8==p["burst_bytes"]
        assert int(dev["NUM_BANKS"])==16 and int(dev["NUM_PIM_BLOCKS"])==8
        assert math.isclose(float(dev["tCK"]),self.pim_cycle_ns,rel_tol=1e-12)
        assert system["ADDRESS_MAPPING_SCHEME"]==p["mapping"]
        self.dla_model=None
        if "gpu_trace" in self.data:
            from .dla_trace import DlaModel
            self.dla_model=DlaModel(self.gpu,self.data["gpu_trace"],self.tick_hz)
        effective_columns=int(dev["NUM_COLS"])//int(dev["BL"])
        per_rank_mib=int(dev["NUM_ROWS"])*effective_columns*32*16//2**20
        assert p["memory_mib"]==p["channels"]*p["total_ranks"]*per_rank_mib
    @property
    def timing_status(self):
        status=dict(model="architectural_resource_estimate",device_measured=False,
            empirical_error=None,host_runtime_included=False,
            nominal="serialized compute plus memory plus device descriptor",
            bounds="overlap assumptions, not measured confidence intervals",
            pim="real backend transactions and kernel cycles",
            dla="explicit index/ALU and traffic estimate; not a profiled HIP kernel")
        if self.dla_model is not None:
            status.update(dla="event-driven SIMT address trace with L2 and finite HBM queues",
                          dla_model="simt_trace_v1",native_gfx9_isa=False,
                          dla_cache="cold per operation",parameter_provenance=self.data["gpu_trace"]["provenance"])
        return status
    @property
    def pim_cycle_ns(self):
        return self.pim["cycle_ticks"]*10**9/self.data["tick_hz"]
    @property
    def unit_rows(self):return 64*self.pim["channels"]
    def cost(self,read_bytes=0,write_bytes=0,vector_instructions=0,
             parallel_workgroups=120,matrix_flops=0,descriptor=True):
        g=self.gpu
        active=max(1,min(g["compute_units"],parallel_workgroups))
        lane_rate=active*g["simds_per_cu"]*g["simd_lanes"]*self.gpu_hz
        vector_s=vector_instructions/lane_rate
        matrix_s=matrix_flops/(active*g["fp16_matrix_flops_per_cu_cycle"]*self.gpu_hz)
        compute=math.ceil(max(vector_s,matrix_s)*self.tick_hz)
        memory=math.ceil((read_bytes+write_bytes)/(g["memory_bandwidth_GBs"]*10**9)*self.tick_hz)
        desc=0
        if descriptor:
            desc=math.ceil(g["descriptor_words"]*g["descriptor_word_cycles"]/
                           self.gpu_hz*self.tick_hz)
            desc+=math.ceil(g["descriptor_words"]*4/(g["memory_bandwidth_GBs"]*10**9)*self.tick_hz)
        return Cost(int(read_bytes),int(write_bytes),int(vector_instructions),
                    compute,memory,desc,max(compute,memory)+desc,compute+memory+desc)
    def linear(self,m,n,batch,with_bias=False):
        reads=(m*n+batch*n)*2+(m*2 if with_bias else 0);writes=batch*m*2
        # Vector FMA + FP16->FP32 weight conversion + row reduction.
        vector=2*batch*m*n+batch*n+batch*m*(n-1)+(batch*m if with_bias else 0)
        vc=self.cost(reads,writes,vector,max(1,math.ceil(m*batch/4)))
        # An alternative 16x16 MFMA tile program explicitly computes padded columns.
        mf=self.cost(reads,writes,batch*m if with_bias else 0,max(1,math.ceil(m/16)*math.ceil(batch/16)),
                     matrix_flops=2*math.ceil(m/16)*16*n*math.ceil(batch/16)*16)
        return vc if vc.upper_ticks<=mf.upper_ticks else mf
    def elementwise(self,name,elements,rows=1,hidden=1,read_bytes=None,write_bytes=None):
        if read_bytes is None:read_bytes=elements*2
        if write_bytes is None:write_bytes=elements*2
        rate=4 if self.gpu["sfu_quarter_rate"] else 1
        if name=="rms_norm":
            # FP32 conversion, square/reduction, normalize, affine and store.
            instructions=5*elements+rate*rows
        elif name.startswith("norm"):
            # Conversion, reductions, variance, affine multiply/add, rsqrt per row.
            instructions=8*elements+rate*rows
        elif name=="softmax":
            instructions=5*elements+rate*(elements+rows)
        elif name=="gelu":
            # tanh(z)=2/(1+exp(-2z))-1: 13 ALU + exp/reciprocal.
            instructions=(13+2*rate)*elements
        elif name=="silu_gate":instructions=(5+2*rate)*elements
        elif name=="rope":instructions=6*elements
        elif name=="argmax":instructions=2*elements
        elif name.startswith("residual"):instructions=3*elements;read_bytes*=2
        elif name=="attention_scale":instructions=2*elements
        elif name=="linear_bias":instructions=3*elements
        else:instructions=3*elements
        workgroups=rows if name in ("softmax","argmax") else math.ceil(elements/256)
        return self.cost(read_bytes,write_bytes,instructions,max(1,workgroups))
    def dla(self,source_bytes,elements,write_bytes=0):
        # Architectural masks/shifts/adds estimate for the layout index program.
        # This operation count is an assumption, including under Scheme9.
        return self.cost(source_bytes,write_bytes,9*elements,math.ceil(elements/256))
    def trace_cost(self,detail):
        g=self.gpu
        reads=int(detail.get("read_lane_bytes",0));writes=int(detail.get("write_lane_bytes",0))
        physical=int(detail.get("hbm_read_bytes",0)+detail.get("hbm_write_bytes",0))
        memory=math.ceil(physical/(g["memory_bandwidth_GBs"]*10**9)*self.tick_hz)
        issue=g["wave_lanes"]//g["simd_lanes"]
        compute=math.ceil(detail.get("alu_wave_instructions",0)*issue/
                         (g["compute_units"]*g["simds_per_cu"])*self.tick_hz/self.gpu_hz)
        descriptor=len(detail["kernels"])*g["descriptor_words"]*g["descriptor_word_cycles"]*self.tick_hz//self.gpu_hz
        ticks=int(detail["simulated_ticks"])
        return Cost(reads,writes,int(detail.get("active_lane_instructions",0)),compute,memory,
                    descriptor,ticks,ticks,detail)
    def pack_cost(self,layout,source_bytes=None):
        if self.dla_model is None:
            physical=layout.physical_rows*layout.physical_cols
            return self.dla(layout.matrices*layout.rows*layout.cols*2 if source_bytes is None else source_bytes,
                            physical,physical*2)
        rows,cols=layout.rows,layout.cols
        token_major=hasattr(layout,"column_blocks")
        if source_bytes is not None:
            if source_bytes==0:
                return self.trace_cost(self.dla_model.profile(
                    ("empty_pack",layout.image.size),
                    [self.dla_model.clear_kernel(layout.image.size)]))
            stride=layout.matrices*(rows if token_major else cols)*2
            if source_bytes%stride:
                raise ValueError("Initialization source bytes do not match a full prefix")
            if token_major:cols=source_bytes//stride
            else:rows=source_bytes//stride
        _,detail=self.dla_model.pack(layout,None,rows,cols,token_major=token_major,execute=False)
        return self.trace_cost(detail)
    def minimal_transfer(self,bytes_):
        ticks=math.ceil(bytes_/(self.gpu["gpu_pim_bandwidth_GBs"]*10**9)*self.tick_hz)
        return Cost(int(bytes_),0,0,0,ticks,0,ticks,ticks)
