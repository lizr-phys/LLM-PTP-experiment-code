"""All-layer resident attention experiment through the existing gem5 backend."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import site
import sys
import time

ROOT = Path("/home/lizr/projects/PAISE")
site.addsitedir("/home/lizr/software/venvs/research-base/lib/python3.14/site-packages")
sys.path[:0] = [str(ROOT / name) for name in ("src", "tests", "scripts")]

import m5
import numpy as np
from dla_profile_cache import install
from paise.backend import Gem5Backend
from paise.experiment import PaiseExecutor
from paise.hardware import Hardware
from paise.layout import Layout, ColumnSequentialLayout
from paise.model import KVCache, SPECS, softmax
from paise.statistics import Statistics
from replay_pim_fp16 import PIMArithmeticReference

OPS = {"AS": "attention_scores", "AV": "attention_values"}
CATEGORIES = ("dla", "pim_compute", "transfer", "sync", "gpu_compute", "kv_update")


def gpu_cost(hw, b, h, d, c, op):
    vec = b*h*c*d
    if op == "AS":
        return hw.cost(2*(vec+b*h*d), 2*b*h*c, 3*vec, math.ceil(b*h*c/4))
    return hw.cost(2*(vec+b*h*c), 2*b*h*d, 3*vec, math.ceil(b*h*d/4))


def measure(backend, stats, fn):
    before = backend.now()
    start = len(stats.events)
    value = fn()
    counts = Counter()
    cursor = before
    for event in stats.events[start:]:
        if event["start_tick"] != cursor:
            raise ValueError("Gap or overlap in timing intervals")
        counts[event["category"]] += event["duration_ticks"]
        cursor = event["end_tick"]
    if cursor != backend.now() or sum(counts.values()) != cursor-before:
        raise ValueError("Event timeline failed to close")
    if any(key not in CATEGORIES for key in counts):
        raise ValueError(f"Unexpected timing categories {counts}")
    return value, {name: counts[name] for name in CATEGORIES}


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2)+"\n")


class AttentionRun:
    def __init__(self, args, hw, backend, seed):
        self.hw, self.backend, self.args = hw, backend, args
        self.spec = spec = SPECS[args.model]
        self.stats = Statistics(backend)
        self.verify = PIMArithmeticReference()
        self.verify.phase = "decode"
        self.batch, self.heads, self.d = args.batch, spec.heads, spec.head_dim
        self.fixture_kind = "independent seeded FP16 Q/K/V for every model layer"
        self.gpu_penalties = args.gpu_penalties
        self.k, self.v, self.q = self.fixture(seed)
        backend.clear()
        self.cache = KVCache(spec, args.batch, args.capacity)
        self.cache.length = args.context-1
        self.cache.k[..., :self.cache.length, :] = self.k[..., :self.cache.length, :]
        self.cache.v[..., :self.cache.length, :] = self.v[..., :self.cache.length, :]
        self.executor = ex = PaiseExecutor(spec, hw, backend, self.stats, "paise",
                                          args.batch, args.context, "as_av", args.capacity)
        ex.plan = {layer: dict.fromkeys(OPS.values(), "pim") for layer in range(spec.layers)}
        channels = hw.pim["channels"]
        matrices = args.batch*spec.heads
        ex.layout_types = {OPS["AS"]: Layout, OPS["AV"]: ColumnSequentialLayout}
        ex.layout_specs = {OPS["AS"]: (matrices,args.capacity,spec.head_dim,channels,4),
                           OPS["AV"]: (matrices,spec.head_dim,args.capacity,channels,1)}
        self.layout_rows = sum(ex.layout_types[n](*g).span_rows for n,g in ex.layout_specs.items())*spec.layers
        if self.layout_rows > hw.pim["data_rows"]:
            raise ValueError(f"All-layer mirror needs {self.layout_rows} rows, has {hw.pim['data_rows']}")
        _, self.initialization = measure(backend, self.stats, lambda: ex.initialize(None, self.cache))
        self.checks = Counter()
        self.check_errors = {"AS":0., "AV":0.}
        self.stats.events.clear()

    def fixture(self, seed):
        count = self.args.context + (self.args.steps-1 if self.args.growth else 0)
        kvshape = (self.spec.layers, self.batch, self.heads, count, self.d)
        qshape = (self.spec.layers, self.batch, self.heads, self.args.steps, self.d)
        rng = np.random.default_rng(seed)
        return tuple((rng.standard_normal(shape, dtype=np.float32)*.25).astype(np.float16)
                     for shape in (kvshape,kvshape,qshape))

    def digest(self):
        sha = hashlib.sha256()
        for array in (self.k,self.v,self.q):
            sha.update(memoryview(array).cast("B"))
        return sha.hexdigest()

    def step(self, index, choose=None, observe=None):
        a, ex, spec = self.args, self.executor, self.spec
        s = a.context + (max(0,index) if a.growth else 0)
        qindex = max(0,index)
        ex.set_phase("decode", index)
        self.stats.events.clear()
        timed_rows = []
        for layer in range(spec.layers):
            self.stats.events.clear()
            ex.calls.clear()
            k,v = (x[layer,:,:,s-1:s] for x in (self.k,self.v))
            pk,pv = self.cache.write(layer,k,v,s-1)
            if not (np.array_equal(pk[:,:,-1:],k) and np.array_equal(pv[:,:,-1:],v)):
                raise ValueError("KV update failed")
            ex.plan[layer].update(dict.fromkeys(OPS.values(),"pim"))
            _, maintenance = measure(self.backend,self.stats,lambda: ex.kv_update(layer,k,v,s-1,self.cache))
            common = dict(maintenance)
            q = self.q[layer,:,:,qindex:qindex+1]
            p = None
            for op in OPS:
                g = gpu_cost(self.hw,self.batch,self.heads,self.d,s,op).upper_ticks
                g += self.gpu_penalties[op]
                route, ctrl, probe = choose(layer,op,index,s,g) if choose is not None else ("pim",0,False)
                ex.plan[layer][OPS[op]] = route
                fn = (lambda: ex.scores(layer,pk,q)) if op=="AS" else (lambda: ex.values(layer,pv,p))
                def call():
                    if route=="gpu" and self.gpu_penalties[op]:
                        start=self.backend.now()
                        self.backend.elapse(self.gpu_penalties[op])
                        self.stats.record("controlled_gpu_contention","sync",layer,start,self.backend.now())
                    return fn()
                answer, parts = measure(self.backend,self.stats,call)
                elapsed = sum(parts.values())
                if route=="pim":
                    ref = self.verify.scores(layer,pk,q) if op=="AS" else self.verify.values(layer,pv,p)
                    if not np.array_equal(answer.view(np.uint16),ref.view(np.uint16)):
                        raise ValueError(f"PIM FP16 mismatch {index=} {layer=} {op=}")
                else:
                    if elapsed != g:
                        raise ValueError(f"GPU estimate mismatch {elapsed=} {g=}")
                    ref = (np.matmul(pk.astype(np.float32),q.swapaxes(-1,-2).astype(np.float32))
                           .swapaxes(-1,-2) if op=="AS" else np.matmul(p.astype(np.float32),pv.astype(np.float32)))
                    if not np.allclose(answer,ref,atol=.002,rtol=.002):
                        raise ValueError(f"GPU FP32 mismatch {index=} {layer=} {op=}")
                self.checks[route]+=1
                ctrl += observe(layer,op,route,elapsed,g) if observe is not None else 0
                timed_rows.append(dict(step=index,context=s,layer=layer,operator=op,device=route,
                                       gpu_ticks=g,actual_ticks=elapsed,probe=int(probe),control_ns=ctrl,**parts))
                if op=="AS":
                    scaled=(answer.astype(np.float32)/np.sqrt(spec.head_dim)).astype(np.float16)
                    p=softmax(scaled,np.ones((1,1,1,s),dtype=bool))
                    if not np.allclose(p.sum(axis=-1,dtype=np.float32),1.,atol=.002):
                        raise ValueError("Softmax probability check")
                    def scale_softmax():
                        for name in ("attention_scale","softmax"):
                            cost=self.hw.elementwise(name,p.size,self.batch*self.heads,s)
                            self.stats.gpu(name,"gpu_compute",layer,cost)
                    _, soft = measure(self.backend,self.stats,scale_softmax)
                    for name in CATEGORIES:
                        common[name] += soft[name]
                    timed_rows[-1].update({f"kv_{name}": value for name,value in maintenance.items()})
                    timed_rows[-1].update(softmax_ticks=sum(soft.values()))
            for row in timed_rows[-2:]:
                row["common_ticks"] = sum(common.values()) if row["operator"]=="AS" else 0
                for name in CATEGORIES:
                    field = "kv_"+name
                    row.setdefault(field,0)
                row.setdefault("softmax_ticks",0)
        return timed_rows


def run_arm(args, hw, backend, phase, seed, steps, output, policy_factory=None):
    started = time.monotonic()
    block = AttentionRun(args,hw,backend,seed)
    input_sha = block.digest()
    warm_begin = backend.now()
    if args.warmup:
        block.step(-1)
    warm_ticks = backend.now()-warm_begin
    warm_checks = dict(block.checks)
    block.checks.clear()
    chooser, observer, summary = (policy_factory(block) if policy_factory is not None else
                                 (None,None,lambda: {}))
    start = backend.now()
    total = 0
    with (output/f"{phase}.csv").open("x",newline="") as stream:
        writer = None
        for index in range(steps):
            rows = block.step(index,chooser,observer)
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            total += sum(r["actual_ticks"]+r["common_ticks"] for r in rows)
            if index==0 or (index+1)%4==0 or index+1==steps:
                print("ATTENTION_PROGRESS",phase,args.model,args.batch,args.context,
                      index+1,steps,round(time.monotonic()-started,1),flush=True)
    if backend.now()-start != total or sum(block.checks.values()) != steps*block.spec.layers*2:
        raise ValueError("Run timing, coverage, or verification mismatch")
    record = dict(status="passed",phase=phase,model=args.model,layers=block.spec.layers,
                  heads=block.heads,head_dim=block.d,batch=args.batch,
                  context=args.context,capacity=args.capacity,growth=args.growth,
                  steps=steps,seed=seed,input_sha256=input_sha,fixture_kind=block.fixture_kind,
                  tick_hz=hw.tick_hz,initialization=block.initialization,device_ticks=total,
                  warmup_ticks=warm_ticks,warmup_checks=warm_checks,checks=dict(block.checks),
                  layout_rows=block.layout_rows,wall_seconds=time.monotonic()-started,
                  timing_scope="all-layer AS/AV/softmax and resident KV, GPU architectural, PIM simulated",
                  **summary())
    write_json(output/f"{phase}.json",record)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=tuple(SPECS), required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--capacity", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--cal-steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--cal-seed", type=int, default=101)
    ap.add_argument("--growth", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--mode", choices=("trace","live"),default="trace")
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--arm",choices=("paise","paper_ema","w8","static_prior","gate_shared","gate","force_once"))
    ap.add_argument("--gpu-delay-target-ratio",type=float)
    ap.add_argument("--sweep-arms",nargs="+")
    ap.add_argument("--delay-op",choices=tuple(OPS),default="AS")
    ap.add_argument("--bias", type=float,default=-.99)
    ap.add_argument("--output", type=Path,required=True)
    args = ap.parse_args()
    if args.context<=0 or args.batch<=0 or not (1<=args.cal_steps<=args.steps):
        ap.error("Invalid workload")
    if args.context+(args.steps-1 if args.growth else 0)>args.capacity or args.seed==args.cal_seed:
        ap.error("KV capacity too small or training/validation seeds identical")
    args.gpu_penalties = dict.fromkeys(OPS,0)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.gpu_delay_target_ratio is not None:
        from evaluate import rows_at, penalty_targets
        if args.mode!="live" or not args.calibration or args.gpu_delay_target_ratio<=0:
            ap.error("GPU delay stress needs a live mode, independent calibration and positive ratio")
        args.gpu_penalties = penalty_targets(
            args,rows_at(args.calibration),args.gpu_delay_target_ratio,args.delay_op)
        if not args.gpu_penalties[args.delay_op]:
            ap.error("No GPU wait needed at the requested target")
        print("ATTENTION_STRESS",args.gpu_penalties,flush=True)
    hw=Hardware(ROOT/"configs/hardware/gpu_trace_512.json")
    session=Path(__file__).resolve().parent
    install(ROOT,session/"dla-cache",args.output/"dla-cache-audit.json")
    write_json(args.output/"run-config.json",vars(args) | {
        "output": str(args.output),"calibration":str(args.calibration),
        "hardware":hw.data,"numpy_version":np.__version__,"python_version":sys.version,
        "attention_source_sha256":"9fe38b485ae086bc388f7bf834f19c2381d3cf5831f2466c274537637997998e",
        "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hardware_sha256":hashlib.sha256(hw.path.read_bytes()).hexdigest()})
    backend=Gem5Backend(hw,ROOT)
    if args.mode=="trace":
        run_arm(args,hw,backend,"calibration",args.cal_seed,args.cal_steps,args.output)
        run_arm(args,hw,backend,"validation",args.seed,args.steps,args.output)
    else:
        from evaluate import live_policy
        for arm in args.sweep_arms or [args.arm]:
            args.arm=arm
            run_arm(args,hw,backend,args.arm,args.seed,args.steps,args.output,
                    lambda block: live_policy(args,block))
    backend.dump_stats()


if __name__ == "__m5_main__" or __name__ == "__main__":
    main()
