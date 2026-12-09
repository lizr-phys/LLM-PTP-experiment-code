#!/usr/bin/env python3
"""Prepare or run a small M1 campaign using the existing bounded suite."""
import argparse, datetime, json, math, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_m1_suite import read, sha, records, source_fingerprint

def inside(value):
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Keep files inside PAISE: " + str(value))
    return path

def prepare(config, config_path):
    """Resolve real layout geometry without executing a kernel or predicting time."""
    from paise.model import SPECS
    from paise.hardware import Hardware
    from paise.experiment import PaiseExecutor
    from paise.paper import attention_experiment_plan
    if config["offload_policy"] not in ("as_only", "as_av"):
        raise ValueError("This controlled DLA study requires an explicit fixed attention arm")
    if config["modes"] != ["gpu_only", "paise", "ideal"]:
        raise ValueError("Keep the three required comparison modes")
    n, steps, batch = (config[k] for k in ("input_length", "output_length", "batch_size"))
    if min(n, steps, batch) <= 0:
        raise ValueError("Positive lengths and batch required")
    cases = []
    seen = set()
    for item in config["models"]:
        name = item["model"]
        if name in seen:
            raise ValueError("Duplicate model")
        seen.add(name)
        spec = SPECS[name]
        capacity = item["pim_kv_capacity"]
        if capacity != spec.max_sequence or n + steps - 1 > capacity:
            raise ValueError("Formal M1 uses a fixed full-model KV reservation")
        weights = item.get("weights_dir")
        if weights and name != "gpt2_small":
            raise ValueError("The existing pretrained loader only supports GPT2")
        weights_hash = None
        if weights:
            from paise.pretrained import GPT2_SHA256
            weights_hash = sha(inside(weights) / "model.safetensors")
            if weights_hash != GPT2_SHA256:
                raise ValueError("Pinned GPT2 weights changed")
        for hardware in config["hardware"]:
            hw = Hardware(inside(hardware))
            if hw.dla_model is None:
                raise ValueError("Select an existing SIMT trace configuration")
            ex = PaiseExecutor(spec, hw, None, None, "paise", batch, n,
                               config["offload_policy"], capacity)
            layouts = ex.geometry()
            plan = attention_experiment_plan(spec, hw, layouts, config["offload_policy"])
            shapes = {k: dict(logical=[v.matrices, v.rows, v.cols],
                              physical=[v.physical_rows, v.physical_cols],
                              span_rows=v.span_rows, physical_bytes=v.physical_bytes,
                              layout=type(v).__name__)
                      for k, v in layouts.items()}
            counts = {key: sum(layer[key] == "pim" for layer in plan["plan"].values())
                      for key in layouts}
            identifier = name + "-" + hw.data["name"]
            if any(c["id"] == identifier for c in cases):
                raise ValueError("Duplicate model/hardware case")
            cases.append(dict(id=identifier, model=name, hardware=hardware,
                hardware_sha256=sha(inside(hardware)), pim_kv_capacity=capacity,
                weights_dir=weights, weights_sha256=weights_hash,
                data_kind="pretrained_gpt2_fp16" if weights else "deterministic_untrained_full_shape",
                plan=plan, offloaded_layers=counts, layouts=shapes,
                allocated_rows=plan["allocated_rows"],
                available_rows=hw.pim["data_rows"],
                resident_layout_bytes=sum(v.physical_bytes * spec.layers
                    for k, v in layouts.items() if counts[k]),
                canonical_kv_bytes=2 * spec.layers * batch * (n + steps - 1) * spec.hidden * 2))
            del layouts, ex
    gate = read(ROOT / "reports/integration-current.json")
    binary = sha(ROOT / "vendor/gem5-pim/build/X86/gem5.opt")
    if binary != gate["gem5_sha256"] or not gate.get("resident_nonuniform_gemv_passed"):
        raise ValueError("Existing integration evidence no longer matches")
    for path, digest in gate["bridge_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError("Bridge changed since integration verification")
    return dict(schema_version=1, status="prepared_not_simulated", config=config,
        config_path=str(config_path.relative_to(ROOT)), config_sha256=sha(config_path),
        cases=cases, source_sha256=source_fingerprint(), gem5_sha256=binary,
        timing_result_available=False,
        note="Real shape/capacity audit only. No new full-model numerical or timing result.")

def consumed(out, cases, extra=0):
    return extra + sum(float(meta.get("wall_seconds", 0))
        for case in cases for _, _, meta in records(out / case["id"]))

def suite_command(plan, case, out, timeout, budget, policy="strict_gpu"):
    cfg = plan["config"]
    command = [sys.executable, str(ROOT / "scripts/run_m1_suite.py"),
        "--numerical-policy", policy, "--model", case["model"], "--input-length", str(cfg["input_length"]),
        "--output-length", str(cfg["output_length"]), "--batch-size", str(cfg["batch_size"]),
        "--seed", str(cfg["seed"]), "--hardware", case["hardware"],
        "--offload-policy", cfg["offload_policy"],
        "--pim-kv-capacity", str(case["pim_kv_capacity"]),
        "--output-dir", str(out / case["id"]),
        "--run-timeout", str(timeout), "--budget-seconds", str(budget), "--allow-long"]
    if case["weights_dir"]:
        command += ["--weights-dir", case["weights_dir"]]
    return command

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/m1_representative.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--allow-long", action="store_true")
    parser.add_argument("--numerical-policy",choices=["strict_gpu","pim_fp16_reference"],default="strict_gpu")
    parser.add_argument("--diagnostic-budget-record",action="append",default=[],
                        help="Previously consumed numerical diagnosis time also counts against the shared budget")
    parser.add_argument("--run-timeout", type=int, default=1800)
    parser.add_argument("--budget-seconds", type=int, default=7200)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run on Ubuntu")
    if min(args.run_timeout, args.budget_seconds) <= 0:
        parser.error("Positive runtime limits required")
    try:
        extra = 0
        for filename in args.diagnostic_budget_record:
            record=read(inside(filename))
            wall=float(record["wall_seconds"])
            if not math.isfinite(wall) or wall<0:raise ValueError("Invalid external diagnostic runtime")
            extra+=wall
        cfgpath = inside(args.config)
        plan = prepare(read(cfgpath), cfgpath)
        out = inside(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        plan_path = out / "plan.json"
        if plan_path.exists():
            old = read(plan_path)
            if old != json.loads(json.dumps(plan)):
                raise ValueError("Plan/source changed; use a new output directory")
        else:
            plan_path.write_text(json.dumps(plan, indent=2) + "\n")
        commands = [" ".join(suite_command(plan, case, out, args.run_timeout,
                                            args.budget_seconds,args.numerical_policy)) for case in plan["cases"]]
        (out / "commands.txt").write_text(
            "# Reference commands; the study runner enforces ONE shared total budget.\n" +
            "\n".join(commands) + "\n")
        print("M1_PLAN=" + str(plan_path), flush=True)
        if args.plan_only:
            print("M1_PREPARED cases=" + str(len(plan["cases"])) +
                  " full_model_runs=" + str(3 * len(plan["cases"])), flush=True)
            return 0
        if not args.allow_long:
            parser.error("Long simulations need the user's approved limits and --allow-long")
        state = dict(status="running", plan=str(plan_path.relative_to(ROOT)),
                     arguments=vars(args), suites={}, external_diagnostic_wall_seconds=extra)
        state_path = out / "study-state.json"
        if state_path.exists():
            hist = out / "history" / datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            hist.mkdir(parents=True)
            (hist / state_path.name).write_bytes(state_path.read_bytes())
        def save():
            state["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            state["simulation_wall_seconds"] = consumed(out, plan["cases"],extra)
            state_path.write_text(json.dumps(state, indent=2) + "\n")
        try:
            save()
            for case in plan["cases"]:
                own = sum(float(m.get("wall_seconds", 0))
                          for _, _, m in records(out / case["id"]))
                remaining = math.floor(args.budget_seconds - consumed(out, plan["cases"],extra))
                # The suite counts its own past runs; add those back exactly once.
                command = suite_command(plan, case, out, args.run_timeout,
                                        max(1, math.floor(own + remaining)),args.numerical_policy)
                print("M1_STUDY_CASE", case["id"], "remaining_seconds", remaining, flush=True)
                with (out / (case["id"] + ".suite.log")).open("a") as log:
                    proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                state["suites"][case["id"]] = dict(exit_code=proc.returncode,
                    directory=str((out / case["id"]).relative_to(ROOT)))
                save()
                if proc.returncode:
                    raise RuntimeError("Suite failed; stop without spending more budget: " + case["id"])
            command = [sys.executable, str(ROOT / "scripts/summarize_m1_study.py"),
                       "--study-dir", str(out)]
            subprocess.run(command, cwd=ROOT, check=True)
            state["status"] = "passed"
        except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
            state.update(status="failed", error=str(error))
        save()
        print("M1_STUDY_STATE", state_path, state["status"], flush=True)
        return 0 if state["status"] == "passed" else 1
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

if __name__ == "__main__":
    raise SystemExit(main())
