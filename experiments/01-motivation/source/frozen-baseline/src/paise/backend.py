"""gem5 event queue owns every PIMSimulator update; Python never calls runPIM."""
from pathlib import Path
import hashlib
import numpy as np

class Gem5Backend:
    def __init__(self,hardware,root_dir,enable_pim=True):
        import m5
        from m5.objects import (AddrRange,PIMSim,Root,SimpleMemory,SrcClockDomain,System,
                                SystemXBar,VoltageDomain)
        self.m5=m5;self.hw=hardware
        self.idle_skip=enable_pim
        m5.ticks.setGlobalFrequency(hardware.tick_hz)
        p=hardware.pim
        system=System(mmap_using_noreserve=True)
        system.clk_domain=SrcClockDomain(clock=f'{hardware.tick_hz//p["cycle_ticks"]}Hz',voltage_domain=VoltageDomain())
        system.mem_mode="timing";system.cache_line_size=32
        system.mem_ranges=[AddrRange(f'{p["memory_mib"]}MiB')]
        system.membus=SystemXBar(width=32)
        system.system_port=system.membus.cpu_side_ports
        system.mem=PIMSim(range=system.mem_ranges[0],filePath=str(root_dir),
                          deviceConfigFile=p["device_ini"],systemConfigFile=p["system_ini"],
                          pimCycle=f'{hardware.pim_cycle_ns:.15g}ns',
                          pimChannels=p["channels"],pimRanks=p["ranks"],
                          traceFile="m1-"+hashlib.sha256(str(m5.options.outdir).encode()).hexdigest()[:12]+".trace")
        if not enable_pim:
            # No CPU, DMA or PIM request occurs in GPU-only. GPU traffic/time
            # remains the same resource model; avoid ticking unused PIM banks.
            system.mem=SimpleMemory(range=system.mem_ranges[0])
        system.mem.port=system.membus.mem_side_ports
        self.root=Root(full_system=False,system=system)
        self.system=system;self.mem=system.mem
        m5.instantiate()
    def now(self):return int(self.m5.curTick())
    def elapse(self,ticks):
        if ticks<=0:return
        exclusive=self.idle_skip and self.mem.beginTensorIdle()
        try:
            event=self.m5.simulate(int(ticks))
        finally:
            if exclusive:self.mem.endTensorIdle()
        if event.getCause()!="simulate() limit reached":
            raise RuntimeError(f"Unexpected GPU interval exit: {event.getCause()}")
    def wait_idle(self):
        limit=100000
        while not self.mem.tensorIdle() and limit:
            self.elapse(self.hw.pim["cycle_ticks"]);limit-=1
        if not limit:raise RuntimeError("Backend never became idle")
    @staticmethod
    def half_words(array):
        return np.asarray(array,np.float16).ravel().view(np.uint16).tolist()
    def finish(self,accepted):
        if not accepted:raise RuntimeError("Tensor backend rejected a concurrent request")
        event=self.m5.simulate(10*self.hw.tick_hz)
        if event.getCause()!="paise_tensor_complete" or self.mem.tensorError():
            raise RuntimeError(self.mem.tensorError() or event.getCause())
        if self.mem.tensorBusy():raise RuntimeError("Completion before backend retirement")
        return list(self.mem.tensorCycles())
    def load(self,name,layout):
        rate=self.hw.gpu["gpu_pim_bandwidth_GBs"]*self.hw.pim_cycle_ns
        return self.finish(self.mem.loadTensor(name,layout.physical_rows,
                            layout.physical_cols,self.half_words(layout.image),rate))
    def run(self,name,inputs):
        cycles=self.finish(self.mem.runTensor(name,self.half_words(inputs)))
        return np.asarray(self.mem.tensorResult(),np.uint16),cycles
    def update(self,name,words,masks,values,merge_ticks=0):
        rate=self.hw.gpu["gpu_pim_bandwidth_GBs"]*self.hw.pim_cycle_ns
        delay=(merge_ticks+self.hw.pim["cycle_ticks"]-1)//self.hw.pim["cycle_ticks"]
        return self.finish(self.mem.updateTensor(name,words,masks,values,rate,int(delay)))
    def ideal_update(self,name,words,masks,values):
        self.wait_idle()
        before=self.now()
        self.mem.idealUpdateTensor(name,words,masks,values)
        if self.now()!=before:raise RuntimeError("Ideal oracle advanced time")
    def clear(self):
        self.wait_idle();self.mem.clearTensors()
    def dump_stats(self):
        self.m5.stats.dump()
