"""Build a conservative GPT-2 request estimate from six native timing probes."""
import json
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent


def main():
    driver = run_path(str(HERE / "run-gpt-long-request.py"))
    base = driver["BASE"]
    boundary = driver["BOUNDARY"]
    profile = HERE / "gpt-c512-r64"
    setup, native, witnesses = driver["measure_probes"](profile)
    plan = run_path(str(HERE.parent / "scheduling-scale-20261122-3B8ksf/choose-dual-prefix.py"))
    model = base["SPECS"]["gpt2_small"]
    hw = base["Hardware"](base["HARDWARE"])
    b, c, r = (driver[k] for k in ("BATCH","CONTEXT","STEPS"))
    tail = plan["tail_cost"]
    common = plan["gpu_common"]
    reference = plan["prefix"]
    keys = ("gpu_scores", "gpu_values")
    canonical = None
    reductions = []
    for witness in witnesses:
        measured = json.loads((profile/witness["path"]).read_text())
        for sample in measured["rows"]:
            if canonical is None:
                canonical = sample["canonical_kv_ticks"]
            assert canonical == sample["canonical_kv_ticks"] == sample["split_parts"]["kv_update"]
            assert sample["split_parts"]["gpu_compute"] == sum(
                tail(hw,model,b,sample["context"],sample["tail"],op) for op in ("AS","AV"))
            assert sample["full_gpu_attention_ticks"] == canonical + sum(
                getattr(reference,key)(hw,model,b,sample["context"]).upper_ticks for key in keys)
            reductions.append(1-sample["serial_split_ticks"]/sample["full_gpu_attention_ticks"])
    shared = sum(common(hw,model,b,z,canonical) for z in range(c,c+r))
    base_ticks = shared + model.layers * sum(
        getattr(reference,key)(hw,model,b,z).upper_ticks for z in range(c,c+r) for key in keys)
    candidate_gpu = shared + model.layers * sum(
        tail(hw,model,b,z,z-c+1,op) for z in range(c,c+r) for op in ("AS","AV"))
    layout = model.layers * setup
    device = model.layers * r * native
    control = round(boundary["PRESSURE"]*hw.tick_hz/1e9)
    common_prompt = boundary["common_prompt"](model.name,b,c,"recorded_graph")["total_ticks"]
    cold = base_ticks + common_prompt
    candidate = candidate_gpu + layout + device + control + common_prompt
    archive = json.loads((HERE/"gpt-c512-heldout/summary.json").read_text())
    selected, = [x for x in archive["coverage"] if x["output_steps"]==r]
    assert base_ticks == selected["paise_ticks"] == selected["manuscript_ticks"] == selected["eight_stop_ticks"]
    report = dict(status="passed", scope="Six isolated native PIM endpoints with full GPU architecture shape pricing",
                  batch=b, context=c, steps=r, layers=model.layers, outputs_per_arm=b*r,
                  native_queries=12, native_witnesses=witnesses,
                  sampled_attention_segment_reduction_range=[min(reductions),max(reductions)],
                  sampled_max_native_ticks_per_layer_decode_step=native,
                  original_request_ticks=cold, candidate_request_ticks=candidate,
                  candidate_grown_tail_and_shared_gpu_ticks=candidate_gpu,
                  candidate_native_ticks=device, candidate_layout_ticks=layout,
                  candidate_stress_control_ticks=control, common_prompt_ticks=common_prompt,
                  request_reduction=1-candidate/cold, candidate_normalized_to_paise=candidate/cold,
                  limitation="The maximum of the observed endpoint prices is charged at every layer and step. The full R64 numerical graphs are independently checked.")
    with (profile/"endpoint-priced-request.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

