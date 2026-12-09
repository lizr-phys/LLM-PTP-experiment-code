#!/usr/bin/env python3
"""Serial M1-only Llama study using the existing simulator and exact FP16 replay."""
import argparse, csv, datetime, json, math, os, re, signal, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
from paise.motivation import read_json as read, dump_json as dump, sha, m1_measure
from paise.model import SPECS
from paise.hardware import Hardware
from run_m1_batch import inside
from validate_m1_trajectory import qualify
from compare_m1 import CORE
from run_logged import git_state

def need(ok, message):
    if not ok: raise ValueError(message)

def utc():
    return datetime.datetime.now(datetime.UTC).isoformat()

def proc_table():
    rows = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit(): continue
        try:
            text = (path/"stat").read_text()
            fields = text[text.rfind(")")+2:].split()
            if fields[0] == "Z": continue
            rows[int(path.name)] = dict(ppid=int(fields[1]), rss_kib=int(fields[21])*os.sysconf("SC_PAGE_SIZE")//1024)
        except (OSError, ValueError, IndexError): pass
    return rows

def descendants(pid, table):
    wanted = {pid}
    while True:
        more = {p for p, r in table.items() if r["ppid"] in wanted}
        if more <= wanted: return wanted & table.keys()
        wanted |= more

def meminfo():
    data = {k:int(v.strip().split()[0]) for k,v in
            (line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())}
    return data["MemAvailable"], data["SwapTotal"]-data["SwapFree"]

def monitor(pid, label, out, limits, save_tick):
    available, swap_start = meminfo()
    summary = dict(started_utc=utc(), peak_process_tree_rss_kib=0,
                   min_mem_available_kib=available, max_swap_growth_kib=0, samples=0)
    file = out/"memory-samples.csv"
    new = not file.exists()
    with file.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["utc","label","root_pid","tree_rss_kib",
            "mem_available_kib","swap_used_kib","swap_growth_kib"])
        if new: writer.writeheader()
        low_count = 0
        while True:
            table = proc_table()
            if pid not in table: break
            pids = descendants(pid, table)
            rss = sum(table[p]["rss_kib"] for p in pids)
            available, swap_used = meminfo()
            growth = max(0, swap_used-swap_start)
            writer.writerow(dict(utc=utc(),label=label,root_pid=pid,tree_rss_kib=rss,
                mem_available_kib=available,swap_used_kib=swap_used,swap_growth_kib=growth))
            stream.flush()
            summary["samples"] += 1
            summary["peak_process_tree_rss_kib"] = max(summary["peak_process_tree_rss_kib"],rss)
            summary["min_mem_available_kib"] = min(summary["min_mem_available_kib"],available)
            summary["max_swap_growth_kib"] = max(summary["max_swap_growth_kib"],growth)
            low_count = low_count+1 if (available < limits["min_available_mib"]*1024 or
                growth > limits["max_swap_growth_mib"]*1024) else 0
            save_tick(summary)
            if low_count >= 2:
                summary.update(resource_guard_triggered=True,ended_utc=utc())
                dump(out/(label+"-resource-stop.json"),summary)
                # Only terminate this job's payload; its existing logger records the actual exit.
                targets = []
                for p in pids:
                    try:
                        command = Path(f"/proc/{p}/cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")
                    except OSError: continue
                    if ("gem5.opt" in command or "tests/replay_pim_fp16.py" in command) and os.getpgid(p)==p:
                        targets.append(p)
                for p in targets:
                    try: os.killpg(p,signal.SIGTERM)
                    except ProcessLookupError: pass
                time.sleep(5)
                for p in targets:
                    try: os.killpg(p,signal.SIGKILL)
                    except ProcessLookupError: pass
                raise RuntimeError("Memory guard stopped "+label+"; preserve resource-stop.json and raw failure logs")
            time.sleep(limits["memory_sample_seconds"])
    summary["ended_utc"] = utc()
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/experiments/m1_llama_main_20261022.json")
    parser.add_argument("--output-dir",default="results/m1-llama-20261022-v2")
    parser.add_argument("--allow-long",action="store_true")
    args = parser.parse_args()
    need(sys.platform=="linux","Execute on Ubuntu")
    need(args.allow_long,"This authorized long campaign requires --allow-long")
    configpath=inside(args.config);cfg=read(configpath);out=inside(args.output_dir)
    need(cfg["model"]=="llama2_7b" and cfg["batches"]==[1,2,4] and cfg["optional_batch"]==8,
         "Only the authorized Llama batches")
    need(cfg["pim_kv_capacity"]==1024 and cfg["output_length"]==4 and cfg["seed"]==7
         and cfg["offload_policy"]=="as_av" and cfg["modes"]==["gpu_only","paise"],
         "Fixed workload controls changed")
    selected=[(c["id"],c["input_length"],c["bandwidth_GBs"]) for c in cfg["conditions"]]
    need(bool(selected) and len(set(selected))==len(selected) and
         set(selected)<={("A",128,512),("S",512,512),("W",128,256)},
         "Only explicitly configured retained conditions are permitted")
    need(not cfg["M2"] and not cfg["M3"],"This script is M1 only")
    out.mkdir(parents=True,exist_ok=True)
    planpath=out/"plan.json";statepath=out/"study.json"
    if planpath.exists():
        plan=read(planpath)
        need(plan["config_sha256"]==sha(configpath),"Config changed; retain study")
    else:
        inputs={str(p.relative_to(ROOT)):sha(p) for folder in ("src","scripts","configs","tests")
            for p in (ROOT/folder).rglob("*") if p.is_file() and
            p.suffix in (".py",".json",".ini",".c",".cpp",".h",".hh")}
        plan=dict(config=cfg,config_sha256=sha(configpath),source_sha256=inputs,
                  gem5_sha256=sha(ROOT/"vendor/gem5-pim/build/X86/gem5.opt"),
                  git=git_state(ROOT),created_utc=utc())
        dump(planpath,plan)
    gate=read(ROOT/"reports/integration-current.json")
    need(plan["gem5_sha256"]==gate["gem5_sha256"],"Integration binary differs")
    state=read(statepath) if statepath.exists() else dict(status="prepared",cases={},ledger=[],optional_batch_decisions={})
    need(state["status"] not in ("stopped","running","complete"),"Prior live or failed campaign must be inspected before retry")
    def save():
        state["updated_utc"]=utc();dump(statepath,state)
    def check_core():
        for name,digest in plan["source_sha256"].items():
            if name.startswith(CORE): need(sha(ROOT/name)==digest,"Core source changed: "+name)
    def watch(pid,label,record):
        def update(summary):
            record["memory"]=dict(summary);save()
        summary=monitor(pid,label,out,cfg["limits"],update)
        record["memory"]=summary;save()
    def execute(command,label,reference=False):
        check_core()
        if reference:
            command=[sys.executable,str(ROOT/"scripts/run_logged.py"),"--label","llama-"+label,
                "--timeout",str(cfg["limits"]["per_run_seconds"]),"--seed",str(cfg["seed"]),
                "--config",str(configpath),"--",*command]
        else: command += ["--timeout",str(cfg["limits"]["per_run_seconds"])]
        log=out/(label+".log")
        record=dict(label=label,argv=command,log=str(log),started_utc=utc(),status="running",wall_seconds=0)
        state["ledger"].append(record);save()
        print("LLAMA_START",label,flush=True);begin=time.monotonic()
        with log.open("x") as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,
                stderr=subprocess.STDOUT,start_new_session=True,
                env={**os.environ,"OPENBLAS_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"})
        record["pid"]=process.pid;save()
        watch(process.pid,label,record)
        code=process.wait()
        record.update(exit_code=code,status="completed" if code==0 else "failed",
                      wall_seconds=time.monotonic()-begin,ended_utc=utc());save()
        need(code==0,"Job failed: "+label+"; "+str(log))
        print("LLAMA_COMPLETE",label,round(record["wall_seconds"],2),flush=True)
        return log.read_text()
    def validate(case,condition,batch,capacity):
        params=dict(model=cfg["model"],seed=cfg["seed"],input_length=condition["input_length"],
            output_length=cfg["output_length"],pim_kv_capacity=capacity,
            hardware=condition["hardware"],offload_policy="as_av",modes=cfg["modes"])
        for mode in cfg["modes"]:
            result=read(inside(case[mode])/"result.json")
            need(result["data_kind"]=="deterministic_untrained_full_shape" and
                 result["weights_sha256"] is None and result["weight_generation"]=="quantile16",
                 "Llama weight provenance differs")
        proof=qualify(case,params,batch)
        target=inside(case["directory"])/"comparison.json";dump(target,proof)
        case.update(comparison=str(target),validated=True,
            original_gpu_comparison_passed=proof["passed"],gpu_tokens_equal=proof["gpu_tokens_equal"],
            qualification=proof["qualification"]);save()
        print("LLAMA_VALIDATED",case["id"],proof["qualification"],flush=True)
    def finish_reference(case,label):
        if "reference" in case: return
        target=inside(case["directory"])/"fp16-reference"
        execute([sys.executable,str(ROOT/"tests/replay_pim_fp16.py"),"--pim-run",case["paise"],
                 "--output-dir",str(target)],label+"-reference",True)
        case["reference"]=str(target/"diagnosis.json");save()
    def run_case(condition,batch):
        key=condition["id"]+"-b"+str(batch)
        case=state["cases"].setdefault(key,dict(id=key,condition=condition["id"],batch=batch,
                capacity=1024,directory=str(out/condition["id"]/("b"+str(batch))),reused=False))
        inside(case["directory"]).mkdir(parents=True,exist_ok=True)
        for mode in cfg["modes"]:
            if mode in case: continue
            command=[sys.executable,str(ROOT/"scripts/run_m1.py"),"--model",cfg["model"],
                "--input-length",str(condition["input_length"]),"--output-length",str(cfg["output_length"]),
                "--batch-size",str(batch),"--seed",str(cfg["seed"]),"--hardware",condition["hardware"],
                "--mode",mode,"--pim-kv-capacity","1024","--output-dir",case["directory"],
                "--formal","--allow-long"]
            if mode=="paise": command += ["--offload-policy","as_av"]
            text=execute(command,key+"-"+mode)
            match=re.search(r"M1_OUTPUT_DIRECTORY=(.+)",text)
            need(match is not None,"Missing M1 output directory")
            case[mode]=match.group(1).strip();save()
        finish_reference(case,key)
        validate(case,condition,batch,1024)
    try:
        state["status"]="running";save()
        # Run only the configured user-selected KV1024 comparison.
        for condition in cfg["conditions"]:
            for batch in cfg["batches"]:
                key=condition["id"]+"-b"+str(batch)
                if not state["cases"].get(key,{}).get("validated"): run_case(condition,batch)
            # Decide B8 from actual B2/B4 peaks plus a 1 GiB reserve, without starting an unsafe trial.
            peaks={}
            for batch in (2,4):
                peaks[batch]=max(read(inside(state["cases"][condition["id"]+"-b"+str(batch)][m])/"result.json")
                    ["peak_host_rss_kib"] for m in cfg["modes"])
            predicted=peaks[4]+2*max(0,peaks[4]-peaks[2])
            available,_=meminfo()
            decision=dict(batch=8,b2_peak_rss_kib=peaks[2],b4_peak_rss_kib=peaks[4],
                projected_b8_rss_kib=predicted,reserve_kib=1024*1024,mem_available_kib=available,
                method="B4 peak + 2 * max(0, B4 peak - B2 peak), plus 1 GiB reserve",
                decision="run" if predicted+1024*1024<=available else "skip_host_memory",decided_utc=utc())
            state["optional_batch_decisions"][condition["id"]]=decision;save()
            if decision["decision"]=="run": run_case(condition,8)
            else: print("LLAMA_B8_SKIPPED",condition["id"],json.dumps(decision),flush=True)
        state["status"]="complete";state["completed_utc"]=utc();save()
        print("LLAMA_STUDY_COMPLETE",str(out),flush=True);return 0
    except Exception as exc:
        state.update(status="stopped",failure=str(exc));save()
        print("LLAMA_STUDY_STOPPED",str(exc),file=sys.stderr,flush=True);return 1

if __name__=="__main__": raise SystemExit(main())
