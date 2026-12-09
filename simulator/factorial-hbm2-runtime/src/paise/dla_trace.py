"""Trace-driven SIMT DLA model; no host GPU, HIP binary, or fitted DLA constant.

Numerical transforms run on FP16 bit patterns. Their address programs also feed
a discrete-event CU/L2/HBM model. The enclosing gem5 queue advances by the
resulting device duration; this is not gem5's native gfx9 ISA model.
"""
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
import heapq
import math
import numpy as np

SRC, DST, AUX = 0x10000000, 0x100000000, 0x200000000


@dataclass
class Kernel:
    name: str
    elements: int
    steps: list


def op(name, operand=1):
    """Constant powers of two become masks/shifts; other division is explicit."""
    if name in ("divide", "modulo") and operand > 0 and operand & (operand-1) == 0:
        return ("alu", "shift" if name == "divide" else "bitwise")
    return ("alu", name)


def layout_indices(layout, m, r, c):
    if hasattr(layout, "column_blocks"):
        pr = layout.block_rows(m, c//256, r)
        pc = c % 256
    else:
        pr, pc = layout.row_index(m, r), layout.col_index(m, c)
    return pr*layout.physical_cols+pc


def index_program(layout, rows, cols):
    steps = [op("divide", rows*cols), op("divide", cols), op("modulo", rows),
             op("modulo", cols), op("divide", 64), op("modulo", 64),
             op("multiply"), op("add"), op("multiply"), op("add")]
    if hasattr(layout, "column_blocks"):
        steps += [op("divide", 256), op("modulo", 256), op("multiply"), op("add")]
    else:
        steps += [op("divide", layout.group), op("modulo", layout.group),
                  op("divide", layout.fragment), op("modulo", layout.fragment),
                  op("multiply"), op("add"), op("add")]
    steps+=getattr(layout,"mapping_steps",[])
    return steps


class Memory:
    """Shared sliced set-associative L2, read MSHRs, write-through HBM service.

    L1 is bypassed. Stores do not allocate; sector masks preserve other bytes.
    HBM has finite outstanding requests and a shared bandwidth server.
    Completion latency and slice throughput are versioned simulation inputs.
    """
    def __init__(self, p, bytes_per_cycle):
        self.p = p
        self.line = p["line_bytes"]
        self.sets = p["l2_bytes"]//self.line//p["l2_ways"]
        self.cache = defaultdict(OrderedDict)
        self.pending = {}
        self.requests = []
        self.completions = []
        self.admission_frontier = 0.0
        self.slice_ready = [0.0]*p["l2_slices"]
        self.bus_ready = 0.0
        self.bytes_per_cycle = bytes_per_cycle
        self.count = Counter()

    def retire(self, now):
        while self.requests and self.requests[0][0] <= now:
            heapq.heappop(self.requests)
        while self.completions and self.completions[0][0] <= now:
            _, _, line, write = heapq.heappop(self.completions)
            if not write:
                self.pending.pop(line, None)
                cache = self.cache[line % self.sets]
                cache[line] = None
                cache.move_to_end(line)
                if len(cache) > self.p["l2_ways"]:
                    cache.popitem(last=False)

    def access(self, now, addresses, write):
        if len(addresses) == 0:
            return now
        sectors = np.unique(np.asarray(addresses, np.int64)//self.line).tolist()
        prefix = "write" if write else "read"
        self.count[prefix+"_instructions"] += 1
        self.count[prefix+"_lane_bytes"] += len(addresses)*2
        self.count["coalesced_"+prefix+"_sectors"] += len(sectors)
        done = now
        for line in sectors:
            self.retire(now)
            slice_id = line % self.p["l2_slices"]
            start = max(now, self.slice_ready[slice_id])
            self.slice_ready[slice_id] = start+self.line/self.p["l2_bytes_per_slice_cycle"]
            lookup = start+self.p["l2_hit_cycles"]
            cache = self.cache[line % self.sets]
            if not write and line in cache:
                cache.move_to_end(line)
                self.count["l2_read_hits"] += 1
                ready = lookup
            elif not write and line in self.pending:
                self.count["mshr_merges"] += 1
                ready = max(lookup, self.pending[line])
            else:
                if write:
                    cache.pop(line, None)
                admission = max(lookup,self.admission_frontier)
                if len(self.requests) >= self.p["max_hbm_requests"]:
                    release = heapq.heappop(self.requests)[0]
                    admission = max(admission,release)
                self.admission_frontier = admission
                self.count["hbm_queue_wait_cycles"] += max(0,admission-lookup)
                service = max(admission,self.bus_ready)
                self.bus_ready = service+self.line/self.bytes_per_cycle
                ready = self.bus_ready+self.p["hbm_write_latency_cycles" if write else "hbm_read_latency_cycles"]
                if not write:
                    self.pending[line] = ready
                self.count["hbm_"+prefix+"_bytes"] += self.line
                self.count["hbm_requests"] += 1
                record = (ready,self.count["hbm_requests"],line,write)
                heapq.heappush(self.requests,record)
                heapq.heappush(self.completions,record)
            done = max(done, ready)
        return done


class Simulator:
    def __init__(self, gpu, parameters, tick_hz):
        self.gpu, self.p, self.tick_hz = gpu, parameters, tick_hz
        self.hz = gpu["clock_mhz"]*10**6
        if tick_hz % self.hz:
            raise ValueError("GPU clock must divide gem5 tick frequency exactly")
        if parameters["line_bytes"] < 2 or parameters["line_bytes"] & (parameters["line_bytes"]-1):
            raise ValueError("Power-of-two GPU cache lines required")
        if parameters["l2_bytes"] % (parameters["line_bytes"]*parameters["l2_ways"]):
            raise ValueError("L2 geometry is inconsistent")
        for key in ("l2_bytes","l2_ways","l2_slices","l2_bytes_per_slice_cycle",
                    "l2_hit_cycles","hbm_read_latency_cycles","hbm_write_latency_cycles","max_hbm_requests","waves_per_simd"):
            if parameters[key] <= 0:
                raise ValueError("Nonpositive GPU simulation parameter: "+key)
        if gpu["wave_lanes"] % gpu["simd_lanes"]:
            raise ValueError("Wave width must be a multiple of SIMD width")

    def run(self, kernels, label):
        p, g = self.p, self.gpu
        memory = Memory(p, g["memory_bandwidth_GBs"]*1e9/self.hz)
        width, simds = g["wave_lanes"], g["compute_units"]*g["simds_per_cu"]
        issue_cycles = width//g["simd_lanes"]
        next_issue = [0]*simds
        next_memory_issue = [0]*g["compute_units"]
        counts = Counter()
        now = 0
        kernel_results = []
        launch_cycles = g["descriptor_words"]*g["descriptor_word_cycles"]
        for kernel in kernels:
            if kernel.elements == 0:
                continue
            begin = now
            now += launch_cycles
            waves = math.ceil(kernel.elements/width)
            pending = [deque() for _ in range(simds)]
            active = [0]*simds
            events = []
            sequence = 0

            def push(time, wave, step, ids):
                nonlocal sequence
                sequence += 1
                heapq.heappush(events, (time, sequence, wave, step, ids))

            def simd_id(wave):
                block, within = divmod(wave, g["simds_per_cu"])
                return (block % g["compute_units"])*g["simds_per_cu"]+within

            def admit(wave, time):
                sid = simd_id(wave)
                active[sid] += 1
                ids = np.arange(wave*width, min((wave+1)*width,kernel.elements),dtype=np.int64)
                push(time, wave, 0, ids)

            for wave in range(waves):
                sid = simd_id(wave)
                if active[sid] < p["waves_per_simd"]:
                    admit(wave, now)
                else:
                    pending[sid].append(wave)
            end = now
            while events:
                ready, _, wave, step_index, ids = heapq.heappop(events)
                sid = simd_id(wave)
                if step_index == len(kernel.steps):
                    active[sid] -= 1
                    end = max(end,ready)
                    if pending[sid]:
                        admit(pending[sid].popleft(),ready)
                    continue
                kind, operation = kernel.steps[step_index]
                issue = max(ready,next_issue[sid])
                if kind != "alu":
                    issue = max(issue,next_memory_issue[sid//g["simds_per_cu"]])
                if issue > ready:
                    counts["simd_issue_wait_cycles"] += issue-ready
                    push(issue,wave,step_index,ids)
                    continue
                next_issue[sid] = issue+issue_cycles
                if kind != "alu":
                    next_memory_issue[sid//g["simds_per_cu"]] = issue+issue_cycles
                counts["wave_instructions"] += 1
                counts["active_lane_instructions"] += len(ids)
                if kind == "alu":
                    counts["alu_wave_instructions"] += 1
                    counts["alu_"+operation] += 1
                    latency = p["instruction_latency_cycles"].get(operation,p["instruction_latency_cycles"]["default"])
                    complete = issue+max(issue_cycles,latency)
                else:
                    addresses = operation(ids)
                    if np.any(addresses < 0) or np.any(addresses+1 >= p["address_space_bytes"]):
                        raise ValueError("DLA trace outside GPU memory capacity")
                    complete = max(issue+issue_cycles, memory.access(issue,addresses,kind=="write"))
                push(complete,wave,step_index+1,ids)
            now = math.ceil(end)
            kernel_results.append(dict(name=kernel.name,elements=kernel.elements,waves=waves,
                                       start_cycle=begin,end_cycle=now,cycles=now-begin))
            counts["waves"] += waves
        counts.update(memory.count)
        ticks = now*(self.tick_hz//self.hz)
        return dict(model="simt_trace_v1",operation=label,gpu_cycles=now,simulated_ticks=ticks,
                    gpu_hz=self.hz,tick_hz=self.tick_hz,**dict(counts),kernels=kernel_results,
                    cache_boundary="cold per DLA operation; shared between its internal kernels",
                    memory_policy="L1 bypass, L2 read allocate/write through/no write allocate",
                    native_gfx9_isa=False,host_runtime_included=False,
                    stall_sums_are_exclusive_time=False)


class DlaModel:
    def __init__(self, gpu, parameters, tick_hz):
        self.gpu, self.p, self.tick_hz = gpu, parameters, tick_hz
        self.simulator = Simulator(gpu,parameters,tick_hz)
        self.profiles = OrderedDict()
        self.last = None

    def profile(self,key,kernels):
        if key not in self.profiles:
            self.profiles[key] = self.simulator.run(kernels,key[0])
            if len(self.profiles) > 128:
                self.profiles.popitem(last=False)
        self.profiles.move_to_end(key)
        self.last = self.profiles[key]
        return dict(self.last)

    @staticmethod
    def clear_kernel(elements):
        return Kernel("zero_padding",elements,[op("add"),("write",lambda ids:DST+ids*2)])

    def pack_program(self,layout,valid_rows,valid_cols,token_major):
        count=layout.matrices*valid_rows*valid_cols
        def positions(ids):
            m=ids//(valid_rows*valid_cols);r=(ids//valid_cols)%valid_rows;c=ids%valid_cols
            return m,r,c
        def source(ids):
            m,r,c=positions(ids)
            return SRC+2*((m*valid_cols+c)*valid_rows+r if token_major else ids)
        def destination(ids):
            return DST+2*layout_indices(layout,*positions(ids))
        steps=index_program(layout,valid_rows,valid_cols)
        steps += [("read",source),("write",destination)]
        return [self.clear_kernel(layout.image.size),Kernel("pack",count,steps)],source,destination

    def pack(self,layout,values,valid_rows=None,valid_cols=None,token_major=False,execute=True):
        rows=layout.rows if valid_rows is None else valid_rows
        cols=layout.cols if valid_cols is None else valid_cols
        if not (0<rows<=layout.rows and 0<cols<=layout.cols):
            raise ValueError("Invalid active pack shape")
        kernels,src,dst=self.pack_program(layout,rows,cols,token_major)
        key=("pack",type(layout).__name__,layout.matrices,layout.rows,layout.cols,layout.channels,
             layout.group,rows,cols,token_major)
        if execute:
            values=np.asarray(values,np.float16)
            if values.shape!=(layout.matrices,layout.rows,layout.cols):
                raise ValueError("Pack numerical shape mismatch")
            active=values[:,:rows,:cols]
            source=np.ascontiguousarray(active.transpose(0,2,1) if token_major else active).ravel()
            layout.image.fill(0)
            for begin in range(0,kernels[1].elements,65536):
                ids=np.arange(begin,min(begin+65536,kernels[1].elements),dtype=np.int64)
                layout.image.ravel()[(dst(ids)-DST)//2]=source[(src(ids)-SRC)//2]
        return layout.image,self.profile(key,kernels)

    def input_program(self,layout,active_cols):
        count=layout.matrices*layout.channels_per_group*active_cols
        def decode(ids):
            m=ids//(layout.channels_per_group*active_cols)
            slot=(ids//active_cols)%layout.channels_per_group
            return m,slot,ids%active_cols
        def source(ids):
            m,_,c=decode(ids)
            return SRC+2*(m*active_cols+c)
        def destination(ids):
            m,slot,c=decode(ids)
            if hasattr(layout,"column_blocks"):
                row=layout.block_rows(m,c//256,slot*64)//64
                col=c%256
            else:
                row=(m//layout.group)*layout.channels_per_group+slot
                col=layout.col_index(m,c)
            return DST+2*(row*layout.physical_cols+col)
        steps=index_program(layout,layout.channels_per_group,active_cols)
        steps += [("read",source),("write",destination)]
        size=layout.physical_rows//64*layout.physical_cols
        return [self.clear_kernel(size),Kernel("input_scatter",count,steps)],source,destination

    def inputs(self,layout,queries,active_cols=None,execute=True):
        cols=layout.cols if active_cols is None else active_cols
        if not 0<cols<=layout.cols:
            raise ValueError("Invalid input prefix")
        kernels,src,dst=self.input_program(layout,cols)
        out=None
        if execute:
            query=np.asarray(queries,np.float16)
            if query.shape!=(layout.matrices,layout.cols):
                raise ValueError("Input numerical shape mismatch")
            source=np.ascontiguousarray(query[:,:cols]).ravel()
            out=np.zeros((layout.physical_rows//64,layout.physical_cols),np.float16)
            ids=np.arange(kernels[1].elements,dtype=np.int64)
            out.ravel()[(dst(ids)-DST)//2]=source[(src(ids)-SRC)//2]
        key=("input",type(layout).__name__,layout.matrices,layout.rows,layout.cols,layout.channels,layout.group,cols)
        return out,self.profile(key,kernels)

    def reduce_program(self,layout,rows,bias):
        def address(ids,term):
            m,r=ids//rows,ids%rows
            if hasattr(layout,"column_blocks"):
                block,lane=divmod(term,16)
                pr=layout.block_rows(m,block,r)
            else:
                lane=(m%layout.group)*layout.fragment+term
                pr=layout.row_index(m,r)
            return SRC+2*(pr*16+lane)
        steps=[op("divide",rows),op("modulo",rows),op("multiply"),op("add")]
        steps+=getattr(layout,"mapping_steps",[])
        for term in range(layout.reduction_terms):
            steps += [("read",lambda ids,t=term:address(ids,t)),op("convert"),op("add")]
        if bias:
            steps += [("read",lambda ids:AUX+2*ids),op("add")]
        steps += [op("convert"),("write",lambda ids:DST+2*ids)]
        return [Kernel("output_reduce",layout.matrices*rows,steps)],address

    def reduce(self,layout,partials,rows=None,bias=None,execute=True,bias_present=False):
        rows=layout.rows if rows is None else rows
        if not 0<rows<=layout.rows:
            raise ValueError("Invalid output rows")
        has_bias=bias is not None or bias_present
        kernels,address=self.reduce_program(layout,rows,has_bias)
        result=None
        if execute:
            source=np.asarray(partials,np.uint16).view(np.float16).ravel()
            if source.size!=layout.physical_rows*16:
                raise ValueError("Partial result size mismatch")
            ids=np.arange(layout.matrices*rows,dtype=np.int64)
            gathered=np.stack([source[(address(ids,t)-SRC)//2] for t in range(layout.reduction_terms)],axis=-1)
            if hasattr(layout,"column_blocks"):
                result=np.zeros(len(ids),np.float32)
                for block in range(layout.column_blocks):
                    result+=gathered[:,block*16:(block+1)*16].sum(axis=-1,dtype=np.float32)
            else:
                result=gathered.sum(axis=-1,dtype=np.float32)
            result=result.reshape(layout.matrices,rows)
            if bias is not None:
                result+=np.asarray(bias,np.float32)
            result=result.astype(np.float16)
        key=("output",type(layout).__name__,layout.matrices,layout.rows,layout.cols,layout.channels,layout.group,rows,has_bias)
        return result,self.profile(key,kernels)

    def prepare_update(self,layout,position,kind,values):
        if kind not in ("k","v") or not 0<=position<(layout.rows if kind=="k" else layout.cols):
            raise ValueError("Invalid KV update coordinate")
        values=np.asarray(values,np.float16)
        m,j=np.indices(values.shape,dtype=np.int64)
        m,j=m.ravel(),j.ravel()
        r,c=(np.full(m.size,position),j) if kind=="k" else (j,np.full(m.size,position))
        physical=layout_indices(layout,m,r,c)
        words,masks,payload=(layout.k_update(position,values) if kind=="k" else layout.v_update(position,values))
        word_array=np.asarray(words,np.int64)
        compact=np.searchsorted(word_array,physical//16)*16+physical%16
        kernels=[self.clear_kernel(len(words)*16),
            Kernel("update_scatter",values.size,index_program(layout,layout.rows,layout.cols)+[
                ("read",lambda ids:SRC+2*ids),("write",lambda ids:DST+2*compact[ids])]),
            Kernel("update_word_mask_metadata",len(words)*8,[
                op("bitwise"),op("add"),("write",lambda ids:AUX+2*ids)])]
        key=("kv_index",type(layout).__name__,layout.matrices,layout.rows,layout.cols,layout.channels,layout.group,
             position,kind,tuple(masks))
        return (words,masks,payload),self.profile(key,kernels)

    def merge(self,masks):
        masks=np.asarray(masks,np.uint16)
        partial=np.flatnonzero(masks!=65535)
        def old(ids):return SRC+2*ids
        def new(ids):
            word=partial[ids//16];lane=ids%16
            selected=(masks[word]&(1<<lane))!=0
            return AUX+2*(word[selected]*16+lane[selected])
        kernels=[Kernel("masked_merge",len(partial)*16,[
            ("read",old),("read",new),op("bitwise"),op("select"),
            ("write",lambda ids:DST+2*ids)])]
        key=("kv_merge",tuple(int(x) for x in masks))
        return self.profile(key,kernels)

    @staticmethod
    def apply_merge(old,masks,payload):
        old=np.asarray(old,np.uint16).reshape(-1,16).copy()
        payload=np.asarray(payload,np.uint16).reshape(-1,16)
        for lane in range(16):
            selected=(np.asarray(masks,np.uint16)&(1<<lane))!=0
            old[selected,lane]=payload[selected,lane]
        return old
