#!/usr/bin/env python3
"""Fresh paired host-control benchmark for qualified targeted physical paths."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
import weakref

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from paise.r2c2_feedback import EMAFeedback
from paise.r2c2_warmstart import WarmStartFeedback
from paise.r2c2_fast_stop import FastFreezeController
from paise.r2c2_matched import OnlineController
from paise.r2c2_decision_stop import DecisionStopController
from run_r2c2_b16c512 import sha, dump, stamp, guard
from benchmark_r2c2_control_overhead import drive_legacy

OPS = ("AS", "AV")
PYTHON = "/home/lizr/software/venvs/research-base/bin/python"


def construct(trace):
    variant = trace["variant"]
    if variant in ("fixed", "online", "warmstart"):
        return {op: (WarmStartFeedback(.8, 8) if variant == "warmstart" else EMAFeedback(.8, 8)) for op in OPS}
    if variant in ("fast_1pct", "fast_20pct"):
        return FastFreezeController(trace["prediction"], trace["gpu"], epsilon=.01 if variant == "fast_1pct" else .2)
    if variant == "decision":
        return DecisionStopController(trace["prediction"], trace["gpu"])
    return OnlineController(trace["prediction"], trace["gpu"], "probe_freeze",
                            .01 if variant == "freeze_1pct" else .2)


def choice(trace, state):
    if trace["variant"] in ("fixed", "online", "warmstart"):
        return {op: "pim" if state[op].eta * trace["prediction"][op] < trace["gpu"][op]
                else "gpu" for op in OPS}
    return state.choose()


def update(trace, state, resources, measurements, index):
    if trace["variant"] in ("fixed", "online", "warmstart"):
        if trace["variant"] != "fixed":
            for op, actual in measurements:
                if resources[op] == "pim":
                    state[op].observe(actual, trace["prediction"][op])
    else:
        for op, actual in measurements:
            state.observe(op, resources[op], actual, index)


def drive(trace, state):
    if trace["variant"] in ("fixed", "online", "warmstart"):
        drive_legacy(trace, state, trace["variant"] != "fixed")
    else:
        for index, measurements in enumerate(trace["steps"], 1):
            resources = state.choose()
            for op, actual in measurements:
                state.observe(op, resources[op], actual, index)


def signature(trace, state):
    if trace["variant"] in ("fixed", "online", "warmstart"):
        obj = {op: [s.eta, s.observations, s.updates] for op, s in state.items()}
    else:
        obj = {op: [s.feedback.eta, s.feedback.observations, s.feedback.updates,
                    state.frozen[op], state.pending[op]] for op, s in state.states.items()}
    return json.dumps(obj, sort_keys=True)


def prepare(out):
    guard(out)
    collector = json.loads((out / "collector.json").read_text())
    if collector["status"] != "passed":
        raise ValueError("All registered device runs must finish")
    host = out / "host"
    host.mkdir()
    (host / "workers").mkdir()
    paths = json.loads((out / "original-evidence.json").read_text())
    jobs = [(7, "fixed", Path(paths["fixed"]["path"])),
            (7, "online", Path(paths["online"]["path"])),
            (7, "freeze_1pct", Path(paths["online"]["path"])),
            (7, "freeze_20pct", Path(paths["online"]["path"])),
            (7, "fast_20pct", Path(paths["online"]["path"])),
            (7, "fast_1pct", Path(paths["online"]["path"])),
            (7, "decision", out / "cases/b16-c512-s7-decision-w8-r32"),
            (7, "warmstart", out / "cases/b16-c512-s7-decision-w8-r32"),
            (11, "online", out / "cases/b16-c512-s11-online-r32"),
            (11, "fast_20pct", out / "cases/b16-c512-s11-online-r32"),
            (11, "fast_1pct", out / "cases/b16-c512-s11-online-r32"),
            (11, "decision", out / "cases/b16-c512-s11-decision-w8-r32"),
            (11, "warmstart", out / "cases/b16-c512-s11-decision-w8-r32")]
    traces, qualifications = [], []
    for seed, variant, directory in jobs:
        with (directory / "observations.csv").open() as f:
            rows = list(csv.DictReader(f))
        actual_key = "prediction_base" if "prediction_base" in rows[0] else "predicted_ticks"
        index_key = "stage_step" if "stage_step" in rows[0] else "step"
        first = {op: next(r for r in rows if r["operator"] == op) for op in OPS}
        trace = dict(name=f"s{seed}-{variant}", seed=seed, variant=variant, path=str(directory),
                     prediction={op: float(r[actual_key]) for op,r in first.items()},
                     gpu={op: float(r["gpu_cost_ticks"]) for op,r in first.items()},
                     steps=[[[r["operator"],int(r["actual_ticks"])] for r in rows
                             if int(r[index_key]) == index] for index in range(1,33)],
                     source_sha256={n:sha(directory/n) for n in ("result.json","observations.csv","steps.csv","events.jsonl")})
        state = construct(trace)
        decisions = 0
        for index, measurements in enumerate(trace["steps"], 1):
            resources = choice(trace, state)
            for r in [r for r in rows if int(r[index_key]) == index]:
                if resources[r["operator"]] != r["resource"]:
                    raise ValueError(f"Unqualified host path {trace['name']} step{index}")
                decisions += 1
            update(trace, state, resources, measurements, index)
        expected = signature(trace, state)
        state2 = construct(trace)
        drive(trace, state2)
        if signature(trace,state2) != expected:
            raise ValueError("Timed driver differs from qualifying driver")
        trace["expected_signature"] = expected
        feedback = sum(s.observations for s in state.values()) if variant in ("fixed","online","warmstart") else state.calls
        qualifications.append(dict(name=trace["name"], decisions=decisions, feedback_calls=feedback))
        traces.append(trace)
    plan = dict(registered_at=stamp(), replicates=7, blocks=31, repetitions=128, warmup=20,
                random_seed=20261107, cpu_affinity=max(os.sched_getaffinity(0)),
                gc_enabled=True, tasks_per_controller=32, variants=[t["name"] for t in traces],
                clocks=["perf_counter_ns", "thread_time_ns"], constructors_separate=True,
                deallocation_outside_both_timing_regions=True, sequential_fresh_processes=True,
                composite="Physical device model plus measured local CPython control, serial no-overlap estimate",
                excludes=["parsing","logging","simulation","numerical validation","feedback IPC","dynamic cost-model evaluation"])
    dump(host/"plan.json",plan)
    dump(host/"traces.json",traces)
    dump(host/"qualification.json",dict(status="passed", verified_decisions=sum(q["decisions"] for q in qualifications),items=qualifications))
    runtime = ["scripts/benchmark_r2c2_b16c512.py","src/paise/r2c2_decision_stop.py",
               "src/paise/r2c2_matched.py","src/paise/r2c2_epsilon.py","src/paise/r2c2_feedback.py",
               "src/paise/r2c2_warmstart.py","scripts/benchmark_r2c2_control_overhead.py",
               "src/paise/r2c2_fast_stop.py"]
    dump(host/"runtime.json",{n:sha(ROOT/n) for n in runtime})
    dump(host/"environment.json",dict(python=sys.version, lscpu=subprocess.check_output(["lscpu"],text=True),
         boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(), cpu_affinity=sorted(os.sched_getaffinity(0)),
         clock_perf=vars(time.get_clock_info("perf_counter")), clock_thread=vars(time.get_clock_info("thread_time"))))
    (out/"source/scripts/benchmark_r2c2_b16c512.py").write_bytes(Path(__file__).read_bytes())
    print("HOST_PREPARED",len(traces),flush=True)


def worker(out, replicate):
    host=out/"host"
    for n,h in json.loads((host/"runtime.json").read_text()).items():
        if sha(ROOT/n)!=h:raise ValueError("Host source changed")
    plan=json.loads((host/"plan.json").read_text())
    traces=json.loads((host/"traces.json").read_text())
    os.sched_setaffinity(0,{plan["cpu_affinity"]})
    gc.enable()
    rng=random.Random(plan["random_seed"]+replicate)
    repeats=plan["repetitions"]
    for trace in traces:
        for _ in range(plan["warmup"]):
            state=construct(trace)
            drive(trace,state)
    del state
    directory=host/"workers"/f"replicate-{replicate:02d}"
    directory.mkdir()
    usage_before=resource.getrusage(resource.RUSAGE_SELF)
    started=stamp()
    fields=["replicate","block","order","name","seed","variant","repetitions",
            "setup_wall_ns","setup_cpu_ns","control_wall_ns","control_cpu_ns"]
    count=0
    with (directory/"measurements.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for block in range(plan["blocks"]):
            order=list(traces);rng.shuffle(order)
            for index,trace in enumerate(order):
                wall=time.perf_counter_ns();cpu=time.thread_time_ns()
                states=[construct(trace) for _ in range(repeats)]
                setup_cpu=time.thread_time_ns()-cpu;setup_wall=time.perf_counter_ns()-wall
                wall=time.perf_counter_ns();cpu=time.thread_time_ns()
                for state in states:drive(trace,state)
                control_cpu=time.thread_time_ns()-cpu;control_wall=time.perf_counter_ns()-wall
                for state in (states[0],states[-1]):
                    if signature(trace,state)!=trace["expected_signature"]:
                        raise ValueError("Measured state mismatch")
                writer.writerow(dict(replicate=replicate,block=block,order=index,name=trace["name"],
                     seed=trace["seed"],variant=trace["variant"],repetitions=repeats,
                     setup_wall_ns=setup_wall/repeats,setup_cpu_ns=setup_cpu/repeats,
                     control_wall_ns=control_wall/repeats,control_cpu_ns=control_cpu/repeats))
                first=weakref.ref(states[0]["AS"] if isinstance(states[0],dict) else states[0])
                last=weakref.ref(states[-1]["AS"] if isinstance(states[-1],dict) else states[-1])
                del states,state
                if first() is not None or last() is not None:raise ValueError("Object lifetime crosses timing regions")
                count+=1
            f.flush()
    usage_after=resource.getrusage(resource.RUSAGE_SELF)
    dump(directory/"execution.json",dict(status="passed",replicate=replicate,started_at=started,ended_at=stamp(),
        measurements=count,measurements_sha256=sha(directory/"measurements.csv"),
        cpu_affinity=sorted(os.sched_getaffinity(0)),gc_enabled=gc.isenabled(),
        user_cpu_seconds=usage_after.ru_utime-usage_before.ru_utime,
        system_cpu_seconds=usage_after.ru_stime-usage_before.ru_stime))
    print("HOST_WORKER_COMPLETE",replicate,count,flush=True)


def run(out):
    host=out/"host"
    pids=subprocess.run(["pgrep","-x","gem5.opt"],capture_output=True,text=True).stdout.strip()
    if pids:raise RuntimeError("Device simulation still running; host timing deferred")
    plan=json.loads((host/"plan.json").read_text())
    done=[]
    for replicate in range(plan["replicates"]):
        cmd=[PYTHON,"-B",str(Path(__file__).resolve()),"--output",str(out),"--stage","worker","--replicate",str(replicate)]
        ret=subprocess.run(cmd,cwd=ROOT,env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONHASHSEED":"0"})
        if ret.returncode:raise RuntimeError("Host worker failed")
        done.append(replicate)
        dump(host/"collector.json",dict(status="running",completed=done,planned=plan["replicates"]))
    dump(host/"collector.json",dict(status="passed",completed=done,planned=plan["replicates"]))


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=("prepare","run","worker"),required=True)
    p.add_argument("--replicate",type=int)
    a=p.parse_args();out=a.output.resolve()
    if a.stage=="prepare":prepare(out)
    elif a.stage=="run":run(out)
    else:worker(out,a.replicate)


if __name__=="__main__":main()
