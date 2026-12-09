"""Bounded SE integration fixture; physical-pointer ABI + coherent DMA."""
import argparse,hashlib
from pathlib import Path
import m5
from m5.objects import (
    AddrRange, Cache, PIMCtrl, PIMSim, Process, Root, SEWorkload,
    SrcClockDomain, System, SystemXBar, TimingSimpleCPU, VoltageDomain,
)
p = argparse.ArgumentParser()
p.add_argument("--binary", required=True)
p.add_argument("--rows", type=int, default=64)
p.add_argument("--cols", type=int, default=256)
p.add_argument("--no-caches", action="store_true")
p.add_argument("--bus-width", type=int, default=32)
p.add_argument("--bus-clock", default="2GHz")
p.add_argument("--max-ticks", type=int, default=200_000_000_000)
a=p.parse_args()
root_dir=Path(__file__).resolve().parents[2]
system=System()
system.clk_domain=SrcClockDomain(clock="2GHz",voltage_domain=VoltageDomain())
system.mem_mode="timing"
system.cache_line_size=32
# CPU RAM is rank 1. Rank 0 is private PIM scratch: no physical alias with ELF.
system.mem_ranges=[AddrRange(start=0x10000000,size="256MiB")]
system.membus=SystemXBar(width=a.bus_width)
system.membus.clk_domain=SrcClockDomain(clock=a.bus_clock,voltage_domain=system.clk_domain.voltage_domain)
system.system_port=system.membus.cpu_side_ports
system.cpu=TimingSimpleCPU()
system.cpu.createInterruptController()
system.cpu.interrupts[0].pio=system.membus.mem_side_ports
system.cpu.interrupts[0].int_requestor=system.membus.cpu_side_ports
system.cpu.interrupts[0].int_responder=system.membus.mem_side_ports
if a.no_caches:
    system.cpu.icache_port=system.membus.cpu_side_ports
    system.cpu.dcache_port=system.membus.cpu_side_ports
else:
    system.icache=Cache(size="16KiB",assoc=2,tag_latency=1,data_latency=1,
                        response_latency=1,mshrs=8,tgts_per_mshr=8)
    system.dcache=Cache(size="16KiB",assoc=2,tag_latency=1,data_latency=1,
                        response_latency=1,mshrs=8,tgts_per_mshr=8)
    system.cpu.icache_port=system.icache.cpu_side
    system.cpu.dcache_port=system.dcache.cpu_side
    system.icache.mem_side=system.membus.cpu_side_ports
    system.dcache.mem_side=system.membus.cpu_side_ports
system.mem=PIMSim(range=system.mem_ranges[0],
                  filePath=str(root_dir/"vendor/gem5-pim/ext/pimsim/PIMSimulator"),
                  systemConfigFile="system_hbm_1ch.ini",pimChannels=1,pimRanks=1,
                  backendMemoryMiB=512,
                  traceFile="se-"+hashlib.sha256(str(m5.options.outdir).encode()).hexdigest()[:12]+".trace")
system.mem.port=system.membus.mem_side_ports
system.ctrl=PIMCtrl(pio_addr=0x20000000,pio_latency="10ns",pim_mem=system.mem)
system.ctrl.pio=system.membus.mem_side_ports
system.ctrl.dma=system.membus.cpu_side_ports
binary=str(Path(a.binary).resolve())
system.workload=SEWorkload.init_compatible(binary)
process=Process(cmd=[binary,str(a.rows),str(a.cols)])
system.cpu.workload=process
system.cpu.createThreads()
root=Root(full_system=False,system=system)
m5.instantiate()
process.map(0xFFFF0000,0x20000000,0x1000,False)
# Explicitly mapped, cacheable physical buffers: avoids ambiguous VA->PA pointers.
process.map(0x40000000,0x1F000000,0x00400000,True)
event=m5.simulate(a.max_ticks)
m5.stats.dump()
print("PAISE_EXIT",m5.curTick(),event.getCause(),event.getCode())
if event.getCause() != "exiting with last active thread context" or event.getCode():
    raise SystemExit(event.getCode() or 1)
