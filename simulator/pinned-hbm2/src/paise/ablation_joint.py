"""Joint leave-one-out prototype at the verified short-context all-GPU point.

C keeps the same fixture when A is off. Its table lookup, staging and activation
then use an explicitly priced SOFTWARE path. This is not a paper B rule choice,
a bank-balancing layout, or a general mapped-PIM command implementation.
"""
import math
import numpy as np
from .ablation_fixture import MigrationFixtureExecutor
from .ablation_pilot import PilotExecutor,NAMES
from .ptp_fixture import FixtureCostModel

class SoftwareFixtureCosts(FixtureCostModel):
    def incremental(self,events):
        out,work=super().incremental(events)
        p=self.p;c=self.cycle
        lookups=work.get("sram_lookups",0)
        if lookups:
            out["remap_sync"]-=lookups*p["lookup_latency_cycles"]*c
            out["remap_sync"]+=self.hw.cost(lookups*16,lookups*8,lookups*8,
                max(1,math.ceil(lookups/256)),descriptor=False).upper_ticks
        copies=work.get("table_entry_copies",0);patches=work.get("table_entry_writes",0)
        metadata=(copies*2+patches)*p["mapping_entry_bytes"]
        if metadata:
            out["remap_build"]-=math.ceil(metadata/p["local_buffer_bytes_per_cycle"])*c
            out["remap_build"]+=self.hw.cost(copies*p["mapping_entry_bytes"],
                (copies+patches)*p["mapping_entry_bytes"],4*(copies+patches),
                max(1,math.ceil((copies+patches)/256)),descriptor=False).upper_ticks
        transfer=work.get("migration_read_bytes",0)+work.get("migration_write_bytes",0)
        if transfer:
            # The same PIM read/write/link service remains. GPU-memory staging
            # replaces ATU-local SRAM staging, without removing either direction.
            out["migration"]-=math.ceil(transfer/p["local_buffer_bytes_per_cycle"])*c
            out["migration"]+=math.ceil(transfer/(self.hw.gpu["memory_bandwidth_GBs"]*1e9)*self.hw.tick_hz)
        route=work.get("mirror_route_bytes",0)
        if route:
            out["shadow_update"]-=math.ceil(route/2/p["routed_fp16_lanes_per_cycle"])*c
            out["shadow_update"]-=math.ceil(route*2/p["local_buffer_bytes_per_cycle"])*c
            out["shadow_update"]+=self.hw.cost(route,route,2*route,
                max(1,math.ceil(route/256)),descriptor=False).upper_ticks
        switches=work.get("table_switches",0)
        if switches:
            out["remap_sync"]-=switches*p["atomic_switch_cycles"]*c
            # Explicit software activation/fence latency recipe, inherited from
            # existing L2, write-ack and instruction-latency assumptions.
            cycles=p["software_atomic_l2_cycles"]+p["software_atomic_write_ack_cycles"]+p["software_atomic_instruction_cycles"]
            out["remap_sync"]+=switches*cycles*c
        out={k:v for k,v in out.items() if v}
        if any(v<0 for v in out.values()):raise ValueError("invalid software-path replacement")
        return out,work

def active_v_lookup_grains(fixture,position):
    l=fixture.layout
    m=np.arange(l.matrices,dtype=np.int64)[:,None]
    row=np.arange(l.rows,dtype=np.int64)[None,:]
    scalar=l.block_rows(m,position//256,row)*l.physical_cols+position%256
    words=scalar//16
    return len(np.unique(words//fixture.fabric.active.words_per_grain))

class JointGPUFixtureExecutor(MigrationFixtureExecutor):
    def __init__(self,spec,hw,stats,plan,arm,batch,service,reference_class):
        if not plan.get("joint_prototype_all_GPU_point"):raise ValueError("explicit joint-point protocol required")
        # The separate fixed-PIM bridge's guard stays intact. Here placement
        # comes from the original unbiased pilot selector, not a fixed override.
        super().__init__(spec,hw,stats,plan,dict(arm,B=False),batch,service,reference_class)
        self.arm=arm
        if not arm["A"]:self.fixture_cost=SoftwareFixtureCosts(hw,plan["C_fixture"])
    def initialize_pilot(self,cache):
        super().initialize_pilot(cache)
        entries=self.fixture.grains;entry_bytes=self.contract["C_fixture"]["mapping_entry_bytes"]
        self.fixture_capacity["common_GPU_mapping_metadata_reserved_bytes"]=entries*entry_bytes*2
        if not self.arm["A"]:
            # Generate the identity table on GPU, then software-copy/patch it
            # during C. Shadow storage is reserved equally, not zero-initialized.
            self.stats.gpu("software.identity_mapping_init","dla",0,
                self.hw.cost(0,entries*entry_bytes,entries*3,max(1,math.ceil(entries/256))))
    def choose(self,layer,name,context):
        choice=PilotExecutor.choose(self,layer,name,context)
        if choice[0]!="gpu":
            raise ValueError("point left qualified all-GPU domain; do not silently omit mapped-PIM feedback cost")
        return choice
    def kv_update(self,layer,k,v,start,cache):
        if self.phase=="decode" and layer==0 and not self.arm["A"]:
            count=active_v_lookup_grains(self.fixture,start)
            # Geometry-only prefetch precedes RMW/write; no address generation
            # is charged after the physical request that needs its address.
            self.stats.gpu("software.active_KV_mapping","dla",0,
                self.hw.cost(count*16,count*8,count*8,max(1,math.ceil(count/256)),descriptor=False))
        return super().kv_update(layer,k,v,start,cache)
    def attention(self,name,layer,tensor,query):
        # At this qualified point attention uses its unchanged GPU-resident
        # canonical cache. Physical PIM mirrors still update and migrate.
        # The fixed-PIM companion experiment separately consumes mapped words.
        return PilotExecutor.attention(self,name,layer,tensor,query)
