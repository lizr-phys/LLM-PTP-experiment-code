#!/usr/bin/env python3
"""Fill only the six missing M1 condition/batch pairs with the existing batch runner."""
import argparse, datetime, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from paise.motivation import read_json as read, dump_json as dump, sha
from run_m1_batch import inside
from run_logged import git_state

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiments/m1_grid_20261022.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--allow-long", action="store_true")
    a = p.parse_args()
    if sys.platform != "linux": p.error("Execute on Ubuntu")
    cfgpath = inside(a.config); cfg = read(cfgpath); out = inside(a.output_dir)
    if cfg["batches"] != [1, 2, 4, 8] or len(cfg["conditions"]) != 3:
        p.error("Only the user-requested 3 by 4 grid is authorized")
    out.mkdir(parents=True, exist_ok=True)
    planpath = out / "grid-plan.json"
    if planpath.exists():
        plan = read(planpath)
        if plan["config_sha256"] != sha(cfgpath):
            raise ValueError("Config changed; preserve this result directory")
    else:
        plan = dict(config=cfg, config_sha256=sha(cfgpath), git=git_state(ROOT),
                    script_sha256=sha(Path(__file__)),
                    preserved_figures_sha256={x: sha(inside(x)) for x in cfg["preserved_figures"]},
                    condition_configs={x["id"]: sha(inside(x["config"])) for x in cfg["conditions"]},
                    new_parameter_pairs=6, reused_parameter_pairs=6,
                    per_condition_job_budget_seconds=10800, combined_job_budget_seconds=21600)
        dump(planpath, plan)
    statepath = out / "grid-study.json"
    state = read(statepath) if statepath.exists() else dict(status="prepared", conditions={}, ledger=[])
    def save():
        state["updated_at"] = datetime.datetime.now(datetime.UTC).isoformat()
        dump(statepath, state)
    if state["status"] == "stopped":
        raise ValueError("Prior failure retained; inspect it before any retry")
    try:
        state["status"] = "preparing" if a.plan_only else "running"; save()
        for condition in cfg["conditions"]:
            key = condition["id"]
            if sha(inside(condition["config"])) != plan["condition_configs"][key]:
                raise ValueError("Condition config changed")
            if condition.get("reuse"):
                study = inside(condition["study"])
                if read(study / "study.json")["status"] != "complete":
                    raise ValueError("Reused batch results are incomplete")
                state["conditions"][key] = dict(study=str(study), reused=True, status="complete")
                save(); continue
            target = out / key
            command = [sys.executable, str(ROOT / "scripts/run_m1_batch.py"),
                       "--config", condition["config"], "--output-dir", str(target)]
            if a.plan_only:
                command += ["--plan-only"]; label = key + "-prepare"
            else:
                if not a.allow_long: p.error("The authorized longer campaign requires --allow-long")
                command += ["--allow-long"]; label = key + "-run"
                if state["conditions"].get(key, {}).get("status") == "complete": continue
            log = out / (label + ".log")
            rec = dict(condition=key, argv=command, log=str(log), status="running",
                       started_utc=datetime.datetime.now(datetime.UTC).isoformat())
            state["ledger"].append(rec); save(); begin = time.monotonic()
            print("GRID_START", key, str(log), flush=True)
            with log.open("x", encoding="utf-8") as stream:
                proc = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            rec.update(exit_code=proc.returncode, wall_seconds=time.monotonic()-begin,
                       ended_utc=datetime.datetime.now(datetime.UTC).isoformat(),
                       status="complete" if proc.returncode == 0 else "failed")
            state["conditions"][key] = dict(study=str(target), reused=False,
                status=("prepared" if a.plan_only else "complete") if proc.returncode == 0 else "failed")
            save()
            if proc.returncode: raise RuntimeError("Stop on failed condition: " + key + "; " + str(log))
            print("GRID_COMPLETE", key, round(rec["wall_seconds"], 2), flush=True)
        state["status"] = "prepared" if a.plan_only else "complete"; save()
        if not a.plan_only:
            command = [sys.executable, str(ROOT / "scripts/summarize_m1_grid.py"), "--study-dir", str(out)]
            with (out / "analysis.log").open("x", encoding="utf-8") as stream:
                proc = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            dump(out / "analysis-execution.json", dict(argv=command, exit_code=proc.returncode))
            if proc.returncode: raise RuntimeError("Simulations complete; analysis failed; inspect analysis.log without rerunning simulations")
        print("GRID_STATUS", state["status"], flush=True)
        return 0
    except Exception as exc:
        if state["status"] != "complete": state["status"] = "stopped"
        state["failure"] = str(exc); save()
        print("GRID_ERROR", exc, file=sys.stderr, flush=True); return 1
if __name__ == "__main__": raise SystemExit(main())
