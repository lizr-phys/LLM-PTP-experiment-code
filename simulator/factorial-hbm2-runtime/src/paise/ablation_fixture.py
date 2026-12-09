"""Full-model integration for a declared migration-only C fixture."""
import math
from collections import Counter
import numpy as np
from .ablation_fixed import FixedPimExecutor
from .ablation_pilot import NAMES
from .ptp_fixture import VRemapFixture,FixtureCostModel

class MigrationFixtureExecutor(FixedPimExecutor):
    def __init__(self,spec,hw,stats,plan,arm,batch,service,reference_class):
        if not plan.get("exploratory_fixture_only") or plan.get("paper_layout"):
            raise ValueError("this bridge accepts only the explicitly authorized non-paper fixture")
        if arm["B"]:raise ValueError("this activation diagnostic fixes placement; not a B ablation")
        # The old pilot's C gate is retained. Only this separately authorized
        # fixture bridge owns migration; no production guard or source is edited.
        super().__init__(spec,hw,stats,plan,dict(arm,C=False),batch,service,reference_class)
        self.arm=arm;self.fixture=None
        self.fixture_cost=FixtureCostModel(hw,plan["C_fixture"])
        self.c_work=Counter();self.c_ticks=Counter();self.c_timeline=[]
    def gpu_op(self,name,layer,x,**extra):
        if name=="argmax":
            # Existing forward already emits exactly one argmax. Fix output
            # traffic, never append a second sampler event.
            extra=dict(extra,write_bytes=int(np.prod(x.shape[:-1]))*8)
        return super().gpu_op(name,layer,x,**extra)
    def initialize_pilot(self,cache):
        super().initialize_pilot(cache)
        self.fixture=VRemapFixture(self.layouts[(0,NAMES[1])],
            self.contract["C_fixture"]["management_granularity_bytes"],self.contract["input_length"])
        f=self.fixture.summary()
        accounted=self.footprint["resident_physical_bytes"]+f["spare_reserved_bytes"]
        if accounted>self.hw.pim["memory_mib"]*2**20:raise ValueError("C spare exceeds fixed PIM capacity")
        sram=self.footprint["accounted_sram_bytes"]+self.contract["C_fixture"]["control_metadata_bytes"]
        if sram>self.atu.p["sram_budget_bytes"]:raise ValueError("C control exceeds same SRAM budget")
        self.fixture_capacity=dict(common_active_KV_bytes=self.footprint["resident_physical_bytes"],
            common_reserved_spare_bytes=f["spare_reserved_bytes"],
            common_total_reserved_bytes=accounted,capacity_bytes=self.hw.pim["memory_mib"]*2**20,
            common_SRAM_accounted_bytes=sram,SRAM_budget_bytes=self.atu.p["sram_budget_bytes"],
            logical_KV_capacity=self.kv_capacity)
        self.fixture.verify(self.layouts[(0,NAMES[1])].image,-1,"initialized")
    def charge_extra(self,start):
        cost,work=self.fixture_cost.incremental(self.fixture.ledger.events[start:])
        for category,ticks in cost.items():
            self.emit("fixture."+category,category,0,ticks,incremental_C=True)
        self.c_work.update(work);self.c_ticks.update(cost)
        return work,cost
    def kv_update(self,layer,k,v,start,cache):
        super().kv_update(layer,k,v,start,cache)
        if self.phase=="decode" and layer==0:
            begin=len(self.fixture.ledger.events)
            self.fixture.update(start,v[:,:,0,:].reshape(-1,self.spec.head_dim))
            self.charge_extra(begin)
            self.fixture.verify(self.layouts[(0,NAMES[1])].image,self.token,"after_foreground_KV")
    def attention(self,name,layer,tensor,query):
        if self.phase=="decode" and name==NAMES[1] and layer==0:
            begin=len(self.fixture.ledger.events)
            physical=self.fixture.read_for_pim(tensor.shape[2],self.batch,self.spec.heads)
            if physical.tobytes()!=tensor.tobytes():raise AssertionError("PIM input differs after address translation")
            # Matrix reads are already included in the historical PIM kernel
            # service. Explicit common address-table lookups are charged once.
            lookups=sum(e.units for e in self.fixture.ledger.events[begin:]
                        if e.operation=="read.active" and e.resource=="sram_lookups")
            ticks=self.fixture_cost.common_mac_lookup_ticks(lookups,self.arm["A"])
            self.emit("fixture.pim_mapping","atu" if self.arm["A"] else "dla",0,ticks,
                mapping_lookups=lookups,common_to_C_pair=True)
            self.checks["mapped_V_consumed_by_PIM"]+=1
            tensor=physical
        return super().attention(name,layer,tensor,query)
    def after_token(self,token):
        before=len(self.fixture.ledger.events)
        if self.arm["C"]:
            poll=self.hw.cost(8,0,4,1,descriptor=False)
            self.stats.gpu("fixture.trigger_poll","remap_sync",0,poll)
            self.c_ticks["remap_sync"]+=poll.upper_ticks
            if token==self.contract["C_fixture"]["trigger_after_token"]:
                self.fixture.prepare()
            if self.fixture.fabric.shadow is not None and self.fixture.fabric.state!="ready":
                self.fixture.fabric.copy_step(self.contract["C_fixture"]["copy_chunk_words"])
                self.fixture.verify(self.layouts[(0,NAMES[1])].image,token,"after_copy")
            if self.fixture.fabric.state=="ready":
                self.fixture.fabric.activate()
        work,cost=self.charge_extra(before)
        self.fixture.verify(self.layouts[(0,NAMES[1])].image,token,"after_control")
        self.c_timeline.append(dict(token=token,generation=self.fixture.fabric.active.generation,
            state=self.fixture.fabric.state,pending_copied_words=self.fixture.fabric.copied_words,
            completed_migrations=self.fixture.fabric.completed_migrations,work=work,ticks=cost,
            overlap="serialized; copy and drain costs on critical device path",
            actual_inflight_wait_ticks=0,wait_justification="copy_step/activate completed after all synchronous foreground leases drained"))
