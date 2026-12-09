"""Audit resumption against the next completed *native* step and compare text timing by input."""
import csv
from hashlib import file_digest
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"scheduling-scale-20261122-3B8ksf"


def load(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def raw_tokens(folder):
    with (folder/"tokens.csv").open(newline="") as f:
        a=list(csv.DictReader(f))
    if len(a)!=32 or [int(r["token"]) for r in a]!=list(range(32)):
        raise ValueError("Expected one complete archived native 32-step trial")
    return [int(r["duration_ticks"]) for r in a]


def main():
    recovered=HERE/"gpt-numerical-recovery"
    audit=load(recovered/"recovery-audit.json")
    direct=jsonl(HERE/"gpt-native/steps.jsonl")
    reference=jsonl(OLD/"gpt-full-prefix-once/checkpoint.jsonl")
    n=audit["restored_native_steps"]
    forward=audit["checked_next_step_against_other_full_replay"]
    if audit["status"]!="passed" or forward!=n+1 or len(direct)<=n or sha(recovered/"canonical-suffix.npz")!=audit["checkpoint_sha256"]:
        raise ValueError("A next-step native witness and sealed numerical state are required")
    for old,rebuilt in zip(direct[:n],audit["rows"],strict=True):
        if old["step"]!=rebuilt["step"] or old["output_hash"]!=rebuilt["exact_logit_sha256"]:
            raise ValueError("A previous output changed before sealing the restored boundary")
    if reference[n]["logits_sha256"]!=direct[n]["output_hash"]:
        raise ValueError("Restored next step differs from the continuous native execution")

    # Compare only identical placements, and pair each natural text step with
    # the archived earlier *native* compact-AS run (not the dual-prefix replay).
    before=OLD/"gpt-b16-full"
    mixed=HERE/"gpt-text-pair"
    first=load(before/"inputs.json")
    second=load(mixed/"run-config.json")
    if (OLD/"gpt-b16-full.exit").read_text().strip()!="0" or (
        first["decode_input_sha256"]==second["decode_sha256"] or first["weights_sha256"]!=second["checkpoint_sha256"]
            or second["batch"]!=16 or second["context"]!=480 or second["steps"]!=32):
        raise ValueError("Expected two independent input pairs with the same model and work shape")
    a=jsonl(mixed/"manuscript-ema/steps.jsonl")
    b=jsonl(mixed/"compact-as/steps.jsonl")
    old_a=raw_tokens(before/"paper-ema")
    old_b=raw_tokens(before/"candidate")
    if len(a)!=32 or not len(b):
        raise ValueError("Insufficient reference or natural-text samples")
    diffs=[int(r["ticks"])-old_b[i] for i,r in enumerate(b)]
    if [int(r["ticks"]) for r in a]!=old_a:
        raise ValueError("The architectural all-GPU timings changed on the new independent inputs")
    if any(r["step"]!=i or r["context"]!=480+i or r["checks"]!=12 for i,r in enumerate(b)):
        raise ValueError("The natural-text candidate did not follow compact AS on every layer")
    with (before/"candidate/result.json").open() as f:
        archived_init=json.load(f)["initialization_ticks"]
    full_candidate=mixed/"compact-as/result.json"
    finished=full_candidate.exists()
    final=None
    if finished:
        val=load(full_candidate)
        final=dict(new_init_ticks=sum(val["setup_ticks"].values()),old_init_ticks=archived_init,
                   new_total_plus_host_ms=val["total_plus_host_ms"])
    report=dict(status="passed",restored_previous_steps=n,validated_following_native_step=forward,
                matching_following_native_logit_hash=direct[n]["output_hash"],
                restored_cache_sha256=audit["checkpoint_sha256"],
                independence=dict(scope="Raw same-shape compact-AS device intervals compared across randomized and natural text inputs",
                                  compared_candidate_steps=len(b),compared_baseline_steps=len(a),
                                  candidate_step_tick_differences=diffs,exact_candidate_timing_steps=sum(d==0 for d in diffs),
                                  candidate_completion_receipt_present=finished,finished_candidate=final))
    with (HERE/"continued-native-witness.json").open("x") as out:
        json.dump(report,out,indent=2)
        out.write("\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()

