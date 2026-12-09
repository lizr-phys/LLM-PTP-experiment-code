"""Continue only the owned Llama2 graph from a committed layer using exact host K packing."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from fcntl import LOCK_EX,LOCK_NB,flock
from hashlib import file_digest
import json
import os
from pathlib import Path
from runpy import run_path
import signal
import shutil
from subprocess import Popen
import sys
from time import monotonic,sleep

import numpy as np


HERE=Path(__file__).resolve().parent
OUT=HERE/"llama-c1024-r200-graphs"
CASE=OUT/"seed-93629"
HANDOFF=OUT/"key-pack-handoff"
STATE=CASE/"last-complete-layer.npz"
CASE_EXIT=OUT/"seed-93629.exit"
QUEUE_EXIT=HERE/"llama-c1024-r200-graphs.exit"
QUEUE_PID=HERE/"llama-c1024-r200-graphs.pid"
ADAPTER=HERE/"benchmark-llama-r200-key-pack.py"
DECODER_CHECK=HERE/"validate-llama-r200-key-pack-decode.py"
LEGACY=("run-llama-long-graph.py","--seed","93629","--out","llama-c1024-r200-graphs/seed-93629")
BATCH=8
STEPS=200
DEPTH=32
MIN_MEMORY_KIB=2350000


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def arguments(pid):
    try:
        return tuple(x.decode() for x in (Path("/proc")/str(pid)/"cmdline").read_bytes().split(b"\0") if x)
    except FileNotFoundError:
        return ()


def exact_legacy(pid):
    args=arguments(pid)
    try:
        cwd=(Path("/proc")/str(pid)/"cwd").resolve(strict=True)
    except FileNotFoundError:
        return False
    return bool(args and args[0]==sys.executable and args[1:]==("./"+LEGACY[0],*LEGACY[1:]) and cwd==HERE)


def checkpoint():
    with np.load(STATE,allow_pickle=False) as archive:
        state=json.loads(str(archive["state"]))
    shapes=state["config"]["shape"]
    if (shapes["seed"],shapes["batch"],shapes["context"],shapes["steps"],shapes["layers"])!=(93629,BATCH,1024,STEPS,DEPTH):
        raise ValueError("The live checkpoint has different work")
    count=len(state["layers"])
    marker=CASE/f"layer-{count:02d}.json"
    if not marker.is_file():
        return None
    independent=read(marker)
    if independent!=state["layers"][-1] or independent["layer"]!=count:
        raise ValueError("The sealed checkpoint and committed layer record disagree")
    return count,state["input_sha256"],sha(marker)


def present_proofs():
    pre=HERE/"llama-key-pack-pilot/result.json"
    run=HERE/"llama-key-pack-pilot/full-width-check.json"
    a,b=read(pre),read(run)
    fp=sha(ADAPTER)
    if ((HERE/"llama-key-pack-decode.exit").read_text().strip()!="0"
            or (HERE/"llama-key-pack-pilot.exit").read_text().strip()!="0"
            or a["status"]!="passed" or b["status"]!="passed"
            or a["source_sha256"]!=fp or b["adapter_sha256"]!=fp
            or b["source_sha256"]!=sha(DECODER_CHECK)
            or b["shape"]!={"batch":8,"context":1024,"model":"llama2_7b",
                            "parameter_layer":8,"steps_per_arm":2}
            or [row["packed_arithmetic_ran"] for row in b["cases"]]!=[2,4]
            or any(not row["bitwise_output_and_canonical_kv"] for row in b["cases"])):
        raise ValueError("Require the full-width bitwise adapter proof")
    if any(not r["same_payload_masks_image_and_cost"] or len(r["positions"])<30
           for r in a["target_capacities"]) or len(a["target_capacities"])!=2:
        raise ValueError("Missing measured coverage of both physical key layouts")
    return dict(adapter_sha256=fp,pilot_sha256=sha(pre),full_width_check_sha256=sha(run))


def mem():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise ValueError("Cannot read available memory")


def children(pid):
    try:
        p=Path(f"/proc/{pid}/task/{pid}/children")
        return tuple(int(x) for x in p.read_text().split())
    except FileNotFoundError:
        return ()


@contextmanager
def process_handle(pid):
    fd=os.pidfd_open(pid)
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def pause_memory_waiter(pid):
    args=arguments(pid)
    if not args:
        yield True
        return
    if args!=("bash","./run-llama-r200-whole-av-lane.sh"):
        raise ValueError("The memory waiter is not the previously identified experiment")
    with process_handle(pid) as fd:
        signal.pidfd_send_signal(fd,signal.SIGSTOP)
        try:
            for _ in range(10):
                fields=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
                if fields[0]=="T":
                    break
                sleep(.1)
            else:
                raise ValueError("Could not suspend the waiting experiment")
            yield all(not (args:=arguments(child)) or args[0]=="sleep" for child in children(pid))
        finally:
            signal.pidfd_send_signal(fd,signal.SIGCONT)


def worker():
    provenance=read(HANDOFF/"checkpoint-receipt.json")
    if present_proofs()!=provenance["host_proofs"]:
        raise ValueError("Host optimization proof changed during handoff")
    if sha(STATE)!=provenance["checkpoint_sha256"]:
        raise ValueError("The starting checkpoint changed before the continuation")
    done,_,_=checkpoint()
    if done!=provenance["last_complete_layer"]:
        raise ValueError("The continuation did not receive the intended layer")
    adapter=run_path(str(ADAPTER))
    long=run_path(str(HERE/"run-llama-long-graph.py"))
    cls=adapter["Layout"]
    counts=Counter()
    with adapter["install"]():
        fast=cls.k_update
        def monitored(layout,pos,keys):
            if (type(layout) is not cls or layout.rows not in (1280,2048)
                    or keys.shape!=(256,128) or keys.dtype!=np.float16):
                raise ValueError("A replay tried an unqualified physical K format")
            counts[str(layout.rows)]+=1
            return fast(layout,pos,keys)
        cls.k_update=monitored
        long["run"](93629,CASE)
    expected=(DEPTH-done)*STEPS
    if counts!={"1280":expected,"2048":expected}:
        raise ValueError(f"The full continuation did not exercise both qualified routes: {counts}")
    write(HANDOFF/"finished.json",dict(status="passed",previous_layer=done,optimized_layers=DEPTH-done,
                                     actual_fast_key_updates=dict(counts),
                                     final_comparison_sha256=sha(CASE/"comparison.json")))


def can_release(pid):
    status=Path(f"/proc/{pid}/status").read_text().splitlines()
    anon=next(int(line.split()[1]) for line in status if line.startswith("RssAnon:"))
    return mem()+anon>=MIN_MEMORY_KIB+50000 and shutil.disk_usage(OUT).free>=405000*1024


def continue_process(pid,old,graph,record,proof):
    count,identity,marker_sha=record
    HANDOFF.mkdir()
    saved=HANDOFF/"start-layer.npz"
    os.link(STATE,saved)
    address=sha(saved)
    if sha(STATE)!=address or checkpoint()!=record or not exact_legacy(pid):
        raise ValueError("The completed layer moved while making the checkpoint snapshot")
    write(HANDOFF/"checkpoint-receipt.json",
          dict(last_complete_layer=count,checkpoint_sha256=address,layer_record_sha256=marker_sha,
               input_sha256=identity,legacy_pid=pid,host_proofs=proof))
    signal.pidfd_send_signal(old,signal.SIGTERM)
    deadline=monotonic()+25
    def observed(path):
        return path.read_text().strip() if path.is_file() else ""
    while monotonic()<deadline and not (observed(CASE_EXIT) and observed(QUEUE_EXIT)):
        sleep(.2)
    if (observed(CASE_EXIT)!="143" or observed(QUEUE_EXIT)!="143"
            or exact_legacy(pid) or sha(STATE)!=address):
        raise ValueError("Original process did not terminate at the verified checkpoint")
    flock(graph,LOCK_EX|LOCK_NB)
    available=mem()
    if available<MIN_MEMORY_KIB:
        raise ValueError(f"The resumed graph requires its original memory allowance, found {available} KiB")
    for path in (CASE_EXIT,QUEUE_EXIT,QUEUE_PID):
        path.rename(HANDOFF/path.name)
    QUEUE_PID.write_text(f"{os.getpid()}\n")
    with (OUT/"seed-93629.log").open("a") as log:
        log.write(f"KEY_PACK_HANDOFF after_layer={count} checkpoint={address}\n")
        log.flush()
        cmd=["/usr/bin/time","-v","-o",str(HANDOFF/"continuation.resources.txt"),
             "nice","-n","12",sys.executable,"-B",str(Path(__file__)),"--worker"]
        child=Popen(cmd,cwd=HERE,stdout=log,stderr=log,pass_fds=(graph.fileno(),))
    write(HANDOFF/"continuation-process.json",
          dict(pid=child.pid,command=cmd,memory_kib=available))
    return child


def run_handoff(pid,native_waiter,minimum):
    proof=present_proofs()
    if HANDOFF.exists() or not exact_legacy(pid):
        raise ValueError("Expected one original experiment and a fresh handoff")
    print(f"Waiting for the first sealed layer at or after {minimum} in PID {pid}",flush=True)
    def interrupt(signum,_):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupt)
    child=None
    with process_handle(pid) as old, (OUT/"graph.lock").open("a") as graph:
        while exact_legacy(pid):
            record=checkpoint()
            if record is not None and minimum<=record[0]<DEPTH and can_release(pid):
                with pause_memory_waiter(native_waiter) as waiting:
                    if waiting and exact_legacy(pid) and checkpoint()==record:
                        child=continue_process(pid,old,graph,record,proof)
                        deadline=monotonic()+25
                        while child.poll() is None and mem()>=2280000 and monotonic()<deadline:
                            sleep(.5)
                        break
            sleep(2)
        if child is None:
            raise ValueError("The original replay ended before a checkpoint handoff")
        rc=child.wait()
        CASE_EXIT.write_text(f"{rc}\n")
        QUEUE_EXIT.write_text(f"{rc}\n")
        return rc


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--validate",action="store_true")
    parser.add_argument("--legacy-pid",type=int)
    parser.add_argument("--memory-waiter-pid",type=int)
    parser.add_argument("--minimum-layer",type=int)
    args=parser.parse_args()
    if args.worker:
        worker()
        return
    if args.validate:
        print(present_proofs())
        print("Committed checkpoint",checkpoint())
        if args.legacy_pid is not None and not exact_legacy(args.legacy_pid):
            raise ValueError("The intended legacy process is not running")
        return
    if (args.legacy_pid is None or args.memory_waiter_pid is None or args.minimum_layer is None
            or not 1<=args.minimum_layer<DEPTH
            or os.environ.get("OPENBLAS_NUM_THREADS")!="2"):
        raise ValueError("Use the original two BLAS threads and identify both processes and the checkpoint")
    with (OUT/"key-pack-handoff.lock").open("a") as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        raise SystemExit(run_handoff(args.legacy_pid,args.memory_waiter_pid,args.minimum_layer))


if __name__=="__main__":
    main()
