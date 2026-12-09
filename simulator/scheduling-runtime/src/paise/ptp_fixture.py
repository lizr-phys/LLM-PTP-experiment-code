"""Exploratory C migration fixture; deliberately NOT a paper/M3 layout.

The target is a spare copy of one V0 management grain. It preserves the existing
logical lane ownership and channel/bank fields, so this fixture cannot claim a
bank-balancing kernel benefit. All foreground values are consumed from the
translated physical store; canonical/image comparisons are diagnostics only.
"""
import math
import numpy as np
from .ptp_resources import WorkLedger,integer
from .ptp_address import (WordStore,GrainTable,TableEntry,AddressTranslator,LayoutRouter,
                         MappingFault,UninitializedRead,pim_word_address)
from .ptp_remap import ActiveShadow

class ArrayWordStore(WordStore):
    """Same 32B transaction contract with bounded array storage, not a DRAM model."""
    def __init__(self,capacity_words,ledger):
        self.capacity_words=integer(capacity_words,"capacity_words",1);self.ledger=ledger
        self.data=np.empty((self.capacity_words,32),np.uint8)
        self.initialized=np.zeros(self.capacity_words,np.bool_)
    def require_initialized(self,word):
        word=self.check(word)
        if not self.initialized[word]:raise UninitializedRead(f"word {word} is uninitialized")
        return word
    def inspect(self,word):
        return self.data[self.require_initialized(word)].tobytes()
    def write(self,word,data,operation,resource="pim_write_bytes"):
        word=self.check(word);data=bytes(data)
        if len(data)!=32:raise ValueError("a physical write requires 32B")
        self.data[word]=np.frombuffer(data,np.uint8);self.initialized[word]=True
        self.ledger.record(operation,resource,32)
    def initialize(self,table,image):
        image=bytes(image);count=len(table.entries)*table.words_per_grain
        if len(image)%32 or len(image)>count*32 or set(table.entries)!=set(range(len(table.entries))):
            raise ValueError("dense full-word initialization required")
        addresses=np.array([table.resolve(i) for i in range(count)],np.int64)
        if len(addresses) and (addresses.min()<0 or addresses.max()>=self.capacity_words):
            raise MappingFault("initialization exceeds fixed capacity")
        self.data[addresses]=0
        source=np.frombuffer(image,np.uint8).reshape(-1,32)
        self.data[addresses[:len(source)]]=source
        self.initialized[addresses]=True
        self.ledger.record("initialization","pim_write_bytes",count*32)

class VRemapFixture:
    def __init__(self,layout,grain_bytes,first_position):
        from .layout import ColumnSequentialLayout
        if not isinstance(layout,ColumnSequentialLayout):raise TypeError("V fixture requires existing column-sequential layout")
        self.layout=layout;self.ledger=WorkLedger();self.grain_bytes=integer(grain_bytes,"grain_bytes",32)
        if self.grain_bytes%32:raise ValueError("whole 32B words required")
        self.grains=math.ceil(layout.physical_bytes/self.grain_bytes)
        table=GrainTable(self.grain_bytes,{i:TableEntry(i,"v") for i in range(self.grains)})
        self.memory=ArrayWordStore(2*self.grains*table.words_per_grain,self.ledger)
        self.memory.initialize(table,layout.image.tobytes())
        self.fabric=ActiveShadow(table,self.memory,self.ledger)
        self.translator=AddressTranslator(LayoutRouter(layout),self.fabric)
        word,_=self.translator.router.route(first_position)
        self.source_grain=word//table.words_per_grain
        self.target_grain=self.grains+self.source_grain
        self.frame_check=self._check_frames(table,self.source_grain,self.target_grain)
        self.snapshots=[];self.read_checks=[]
    def _check_frames(self,table,source,target):
        # Local address-field check, not a global native-PIM command allocator.
        preserved=True;rows=set();maximum=0
        for offset in range(table.words_per_grain):
            old=source*table.words_per_grain+offset;new=target*table.words_per_grain+offset
            a=pim_word_address(old,0,self.layout.physical_cols,self.layout.channels,0)
            b=pim_word_address(new,0,self.layout.physical_cols,self.layout.channels,0)
            preserved=preserved and all(a[k]==b[k] for k in ("channel","rank","bank","column"))
            rows.add(b["row"]-a["row"]);maximum=max(maximum,b["row"])
        if not preserved or maximum>=8192 or 0 in rows:
            raise MappingFault("fixture does not preserve bank/channel or legal local rows")
        return dict(channel_bank_column_preserved=True,row_deltas=sorted(rows),max_local_row=maximum,
                    scope="per-tensor local address fields only; no native global allocation/MAC legality certification")
    def prepare(self):
        def validator(old,new):
            if old.granularity_bytes!=new.granularity_bytes:raise MappingFault("changed granularity")
            changed=[g for g in old.entries if old.entries[g]!=new.entries[g]]
            if changed!=[self.source_grain]:raise MappingFault("fixture must move exactly its declared grain")
            self._check_frames(old,self.source_grain,new.entries[self.source_grain].physical_grain)
        self.fabric.prepare({self.source_grain:self.target_grain},validator)
    def update(self,position,values):
        if self.fabric.shadow is not None:
            self.ledger.record("migration.foreground_check","mirror_predicate_words",values.size)
        self.translator.kv_update("v",position,values)
    def read_for_pim(self,context,batch,heads):
        l=self.layout
        m=np.arange(l.matrices,dtype=np.int64)[:,None,None]
        row=np.arange(l.rows,dtype=np.int64)[None,:,None]
        col=np.arange(context,dtype=np.int64)[None,None,:]
        physical_row=l.block_rows(m,col//256,row)
        scalar=physical_row*l.physical_cols+col%256
        words=(scalar//16).ravel();lanes=(scalar%16).ravel()
        unique,inverse=np.unique(words,return_inverse=True)
        with self.fabric.request() as lease:
            payload=self.fabric.read_many(lease,[int(x) for x in unique])
        packed=np.frombuffer(b"".join(payload[int(x)] for x in unique),dtype="<u2").reshape(-1,16)
        bits=packed[inverse,lanes].reshape(l.matrices,l.rows,context)
        logical=bits.view(np.float16).transpose(0,2,1).reshape(batch,heads,context,l.rows)
        self.read_checks.append(dict(context=context,generation=self.fabric.active.generation,
            packed_words=int(unique.size),logical_elements=int(bits.size),
            physical_data_source="ActiveShadow.read_many, not canonical tensor",
            data_read_cost_scope="PIM kernel service already includes matrix reads; functional host gather is emulator work"))
        return logical
    def verify(self,expected_image,token,stage):
        table=self.fabric.active;words=table.words_per_grain
        addresses=np.concatenate([np.arange(table.entries[g].physical_grain*words,
            (table.entries[g].physical_grain+1)*words,dtype=np.int64) for g in sorted(table.entries)])
        if not self.memory.initialized[addresses].all():raise UninitializedRead("active image contains uninitialized words")
        got=self.memory.data[addresses].reshape(-1)[:expected_image.nbytes]
        if got.tobytes()!=expected_image.tobytes():raise AssertionError("mapped physical image differs from canonical packed KV")
        count=self.fabric.copied_words
        if self.fabric.shadow is not None:
            for index in range(count):
                old=self.source_grain*words+index;new=self.target_grain*words+index
                if self.memory.inspect(self.fabric.active.resolve(old))!=self.memory.inspect(new):
                    raise AssertionError("copied Shadow prefix missed a foreground update")
        result=dict(token=token,stage=stage,state=self.fabric.state,generation=table.generation,
            copied_words=count,shadow_prefix_verified_words=count,whole_active_image_bitwise=True)
        self.snapshots.append(result);return result
    def summary(self):
        return dict(scope="exploratory migration-only fixture, not the paper/M3 target",
            source_grain=self.source_grain,target_grain=self.target_grain,granularity_bytes=self.grain_bytes,
            table_entries=self.grains,physical_budget_bytes=self.memory.capacity_words*32,
            spare_reserved_bytes=self.grains*self.grain_bytes,
            frame_check=self.frame_check,completed_migrations=self.fabric.completed_migrations,
            ledger_units=self.ledger.totals(),physical_snapshots=self.snapshots,reads=self.read_checks)

class FixtureCostModel:
    """Positive declared service costs; only incremental C work is added.

    Existing active KV read/merge/write, GPU sources and PIM MAC reads are already
    charged by the common base path. They are retained, never charged twice.
    """
    def __init__(self,hw,parameters):
        self.hw=hw;self.p=parameters;self.cycle=hw.tick_hz//hw.gpu_hz
    def common_mac_lookup_ticks(self,lookups,A=True):
        if A:return math.ceil(lookups/self.p["lookup_ports"])*self.p["lookup_latency_cycles"]*self.cycle
        return self.hw.cost(lookups*16,lookups*8,lookups*8,max(1,math.ceil(lookups/256))).upper_ticks
    def incremental(self,events):
        from collections import Counter
        work=Counter()
        for e in events:
            # New C work has explicit resources. Shared functional emulation is
            # covered by unchanged base GPU/PIM service events, not zero cost.
            if e.operation.startswith(("migration.","mapping.prepare","mapping.clone","mapping.patch",
                                       "mapping.before_switch","mapping.activate","mapping.retire","write.shadow")):
                work[e.resource]+=e.units
        allowed={"plan_builds","table_entry_copies","table_entry_writes","drain_checks","sram_lookups",
                 "migration_read_bytes","migration_write_bytes","migration_progress_updates",
                 "mirror_predicate_words","mirror_route_bytes","mirror_write_bytes","table_switches","retired_grains"}
        if set(work)-allowed:raise ValueError("unpriced C resource: "+str(set(work)-allowed))
        p=self.p;c=self.cycle;out={}
        if work["plan_builds"]:
            out["remap_build"]=work["plan_builds"]*self.hw.cost(32,8,32,1).upper_ticks
        metadata=(work["table_entry_copies"]*p["mapping_entry_bytes"]*2+
                  work["table_entry_writes"]*p["mapping_entry_bytes"])
        if metadata:out["remap_build"]=out.get("remap_build",0)+math.ceil(metadata/p["local_buffer_bytes_per_cycle"])*c
        control=(work["drain_checks"]*p["drain_check_cycles"]+
                 work["sram_lookups"]*p["lookup_latency_cycles"]+
                 work["migration_progress_updates"]*p["progress_update_cycles"]+
                 work["table_switches"]*p["atomic_switch_cycles"]+
                 work["retired_grains"]*p["retire_metadata_cycles"])
        if control:out["remap_sync"]=control*c
        # A predeclared vector predicate plus local metadata read, even for
        # source words not copied yet. No uncharged dirty-word detection.
        n=work["mirror_predicate_words"]
        if n:out["shadow_update"]=self.hw.cost(n*8,0,n*3,max(1,math.ceil(n/256)),descriptor=False).upper_ticks
        read=work["migration_read_bytes"];write=work["migration_write_bytes"]
        bw=self.hw.gpu["gpu_pim_bandwidth_GBs"]*1e9*p["copy_bandwidth_efficiency"]
        if read or write:
            ticks=0
            if read:ticks+=p["read_first_latency_cycles"]*self.hw.pim["cycle_ticks"]+math.ceil(read/bw*self.hw.tick_hz)
            if write:ticks+=p["write_first_latency_cycles"]*self.hw.pim["cycle_ticks"]+math.ceil(write/bw*self.hw.tick_hz)
            ticks+=math.ceil((read+write)/p["local_buffer_bytes_per_cycle"])*c
            ticks+=p["copy_descriptor_cycles"]*c
            out["migration"]=ticks
        mirror=work["mirror_write_bytes"];route=work["mirror_route_bytes"]
        if mirror:
            ticks=p["write_first_latency_cycles"]*self.hw.pim["cycle_ticks"]+math.ceil(mirror/bw*self.hw.tick_hz)
            ticks+=math.ceil(route/2/p["routed_fp16_lanes_per_cycle"])*c
            ticks+=math.ceil(route*2/p["local_buffer_bytes_per_cycle"])*c
            out["shadow_update"]=out.get("shadow_update",0)+ticks
        if any(t<=0 for t in out.values()):raise ValueError("executed C work cannot have nonpositive cost")
        return out,dict(work)
