#!/usr/bin/env python3
"""Independent full-model replay on each recorded GPU/PIM placement."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / directory) for directory in ("src", "tests")]
from paise.model import FunctionalExecutor, KVCache, SPECS, Transformer
from paise.pretrained import GPT2Weights
from replay_pim_fp16 import PIMArithmeticReference


class RecordedAttention(FunctionalExecutor):
    def __init__(self, placements):
        super().__init__()
        self.placements = placements
        self.reference = PIMArithmeticReference()
        self.reference.phase = "decode"

    def scores(self, layer, key, query):
        if self.phase == "decode" and self.placements[(self.token, layer, "attention_scores")] == "pim":
            return self.reference.scores(layer, key, query)
        return super().scores(layer, key, query)

    def values(self, layer, value, probability):
        if self.phase == "decode" and self.placements[(self.token, layer, "attention_values")] == "pim":
            return self.reference.values(layer, value, probability)
        return super().values(layer, value, probability)


def same(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def verify(case, prefix):
    result = json.loads((case / "result.json").read_text())
    with (case / "decisions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    placements = {
        (int(row["token"]), int(row["layer"]), row["operator"]): row["resource"]
        for row in rows
    }
    executor = RecordedAttention(placements)
    spec = SPECS["gpt2_small"]
    weights_dir = ROOT / "data/weights/gpt2/607a30d783dfa663caf39e06633721c8d4cfcd7e"
    weights = GPT2Weights(weights_dir)
    if weights.sha256 != result["weights_sha256"]:
        raise ValueError("Independent replay checkpoint differs")
    model = Transformer(spec, result["seed"], executor, weights=weights)
    cache = KVCache(spec, result["batch"], result["pim_kv_capacity"])
    start = time.monotonic()
    with np.load(case / "numerical.npz", allow_pickle=False) as data, np.load(prefix, allow_pickle=False) as init:
        length = int(init["length"])
        prompt = data["prompt"]
        if length != prompt.shape[1] - 1:
            raise ValueError("Prefix and recorded prompt disagree")
        cache.length = length
        cache.k[..., :length, :] = init["k"]
        cache.v[..., :length, :] = init["v"]
        token = prompt[:, -1:]
        checks = []
        for step in range(result["output_length"]):
            executor.phase = "decode"
            executor.token = step
            logits = model.forward(token, cache)[:, -1, :]
            token = np.argmax(logits, axis=-1).astype(np.int64)[:, None]
            check = dict(token=step, logits=same(logits, data["logits"][step]),
                         hidden=same(model.last_hidden[:, 0], data["hidden"][step]),
                         token_ids=same(token[:, 0], data["tokens"][step]))
            if not all(check[field] for field in ("logits", "hidden", "token_ids")):
                raise ValueError(f"Independent route replay failed at {case}, step {step}")
            checks.append(check)
        key = same(cache.k[..., :cache.length, :], data["key"])
        value = same(cache.v[..., :cache.length, :], data["value"])
        if not key or not value:
            raise ValueError(f"Independent replay final KV differs for {case}")
    return dict(case=str(case), steps=checks, final_key=key, final_value=value,
                elapsed_seconds=time.monotonic()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = []
    for relative, batch in (("stress-01/cases/b8-atu", 8),
                            ("stress-01/cases/b8-full", 8),
                            ("main-01/cases/b4-full", 4)):
        row = verify(args.study / relative, args.study / "prefixes" / f"b{batch}.npz")
        reports.append(row)
        print("INDEPENDENT_ROUTE_PASSED", relative, len(row["steps"]), flush=True)
    with args.output.open("x") as handle:
        json.dump(dict(status="passed", cases=reports,
                       scope="Full decode versus the independent logical FP16 PIM implementation "
                       "and the existing FP32 GPU operators on the recorded placement. "
                       "Input prefix is shared and independently checked across fresh executions."),
                  handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
