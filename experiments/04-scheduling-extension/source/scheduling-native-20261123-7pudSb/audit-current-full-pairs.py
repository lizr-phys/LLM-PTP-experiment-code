"""Report current GPT and Llama artifacts at their actual evidence levels."""
import json
from pathlib import Path
from datetime import datetime
from hashlib import file_digest

HERE=Path(__file__).resolve().parent
REPLAY=HERE/"exact-layer-replay"


def read(path):
    return json.loads(path.read_text())


def worker(path,command):
    if not path.exists():
        return None
    pid=int(path.read_text())
    f=Path(f"/proc/{pid}/cmdline")
    try:
        args=f.read_bytes().replace(b"\0",b" ").decode()
    except FileNotFoundError:
        return None
    return pid if command in args else None


def rows(path,first):
    rows=sorted(path.glob("layer-*.json"))
    if [int(f.stem.rsplit("-",1)[-1]) for f in rows]!=list(range(first,first+len(rows))):
        raise ValueError(f"Missing or inconsistent layers: {path}")
    return rows


def complete_case(path,record,seed,lc,rc):
    finished=path/"comparison.json"
    if not finished.exists():
        return None
    exit_file=path.with_suffix(".exit")
    original_exit=exit_file.exists() and exit_file.read_text().strip()=="0"
    cached_exits=[]
    if not original_exit:
        with finished.open("rb") as f:
            digest=file_digest(f,"sha256").hexdigest()
        for receipt_file in path.parent.glob(path.name+".*.cached.host-adapter.json"):
            status=read(receipt_file)
            exit_file=Path(str(receipt_file).removesuffix(".host-adapter.json")+".exit")
            if (status["status"]=="passed" and status["full_report_sha256"]==digest
                    and exit_file.exists() and exit_file.read_text().strip()=="0"):
                cached_exits.append(exit_file)
    if not original_exit and not cached_exits:
        return None
    result=read(finished)
    if (result["status"]!="passed" or
        (result["layers"],result["steps"],result["batch"],result["context"],
         result["completed_tokens_per_arm"],result["seed"])!=(32,32,8,1024,256,seed) or
         result["input_sha256"]!=record["input_sha256"] or lc+rc!=32):
        raise ValueError("A nominally complete replay does not have the full paired work")
    for arm,k in (("manuscript-ema",32),("dual-prefix",64)):
        p=result["arms"][arm]
        if sum(p["components"].values())!=p["device_ticks"] or (
                p["source_native_queries"],p["interpreted_packed_queries"])!=(lc*k,rc*k):
            raise ValueError("Missing timed device components or PIM arithmetic queries")
    return dict(path=str(finished),percentage=100*result["relative_latency_reduction"],
                fixed_outputs=result["completed_tokens_per_arm"],
                native_source_layers=lc,replayed_layers=rc)


def main():
    g=read(HERE/"gpt-full-paired-verified.json")
    for name in ("gpt-native","gpt-text-pair"):
        if (HERE/(name+".exit")).read_text().strip()!="0":
            raise ValueError("A required GPT native result is not complete")
    data=g["same_compact_AS_two_independent_inputs"]
    if (g["status"]!="passed" or g["shape"]!={"batch":16,"context":480,"steps":32,"layers":12} or
        len({x["input_sha256"] for x in data})!=2 or any(x["tokens_per_arm"]!=512 for x in data)):
        raise ValueError("The GPT paired results disagree")
    s=read(REPLAY/"native-layer-timing.json")
    historical_process=worker(REPLAY/"paired-replay.pid","run-paired-replay.sh")
    cache_process=worker(REPLAY/"paired-cached.pid","run-paired-cached.sh")
    if cache_process is not None and historical_process is not None:
        raise ValueError("Two workers claim identical numerical replay outputs")
    candidate_process=cache_process if cache_process is not None else historical_process
    table=[]
    for profile in s["checkpoints"]:
        raw=HERE/profile["native_source"]
        seed=profile["seed"]
        known=profile["native_layers"]
        target=REPLAY/f"full-seed-{seed}"
        actual=rows(raw,1)
        composed=rows(target,known+1)
        if len(actual)<known or len(composed)>32-known:
            raise ValueError("A saved native layer or the compiled length does not match")
        direct=[]
        for p in actual:
            layer=read(p)
            valid={k:layer[k] for k in ("manuscript-ema","dual-prefix")}==s["layer_device_receipt"]
            direct.append(valid)
        if not all(direct):
            raise ValueError(f"A new native witness changed the replay contract: {raw}")
        witness_paths=(target/"native-overlap.json",
                       REPLAY/f"first-independent-native-overlap-{seed}.json")
        recorded=[read(path) for path in witness_paths if path.is_file()]
        overlaps=[]
        for overlap in recorded:
            if overlap["same_input_sha256"]!=profile["input_sha256"]:
                raise ValueError("An overlap report used a different evaluation input")
            if overlap["status"]=="passed":
                matched=overlap["matched_layer"]
                expected=read(target/f"layer-{matched:02d}.json")["activation_sha256"]
                if (not known<matched<=len(actual) or
                        not overlap["bitwise_prefill_and_both_decode_activations"] or
                        overlap["activation_sha256"]!=expected):
                    raise ValueError("Recorded overlap does not match the evaluated numerical checkpoint")
                overlaps.append(overlap)
        overlap=max(overlaps,key=lambda item:item["matched_layer"]) if overlaps else (
            max(recorded,key=lambda item:item["replay_layers_completed"]) if recorded else None)
        checks=sum(s["layer_device_receipt"][arm]["pim_checks"]
                   for arm in ("manuscript-ema","dual-prefix"))*len(actual)
        collection=dict(seed=seed,native_layers_completed=len(actual),actual_native_pim_checks=checks,
                        numerical_layers_completed=known+len(composed),
                        replayed_layers_completed=len(composed),native_layers_sourced_to_replay=known,
                        native_tensor_overlap=overlap,replay_current_complete=complete_case(target,profile,seed,known,len(composed)))
        table.append(collection)
    fact=dict(timestamp=datetime.now().astimezone().isoformat(),gpt_complete=True,
              gpt_conservative_compact_percentages=[100*pair["conservative_relative_latency_reduction"] for pair in data],
              llama32_direct_process_a=worker(HERE/"llama-queue.pid","llama-queue.sh"),
              llama32_direct_process_b=worker(HERE/"llama-fast-verify-then-run.pid","llama-fast-verify-then-run.sh"),
              llama_replay_worker=candidate_process,
              llama_replay_host_cache=cache_process is not None,llama=table,
              evidence_scopes=dict(direct="Native per-layer PIM plus architecture GPU",
                  replay="Complete staged numerical evaluation with timings from qualified native layer traces",
                  model_inputs="Seeded full Llama2 model shape with fixed token sequences"))
    print(json.dumps(fact,indent=2))


if __name__=="__main__":
    main()

