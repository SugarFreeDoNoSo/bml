"""Validate traces before publishing measured BMLX throughput."""
import argparse
import json
import math
import statistics
from pathlib import Path


def require(value, message):
    if not value:
        raise ValueError(message)


def fields(line):
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def records(text, key):
    return [fields(line) for line in text.splitlines() if line.startswith(key + " ")]


def single(text, key):
    found = records(text, key)
    require(len(found) == 1, key)
    return found[0]


def numbers(data):
    return [int(x) for x in data.rstrip(",").split(",")]


def summarize(reference, distributed):
    for log in (reference, distributed):
        require(log.strip().endswith("COMPLETE"), "incomplete execution")
    prompt = single(reference, "PROMPT")
    require(prompt == single(distributed, "PROMPT"), "prompt mismatch")
    n = int(prompt["n"])
    require(n == len(numbers(prompt["ids"])) and n > 0, "prompt count")
    ref = single(reference, "RUN")
    ids = numbers(ref["ids"])
    require(len(ids) == 9 and int(ref["rep"]) == -1, "local reference")
    resident = single(distributed, "RESIDENT")
    count = int(resident["nodes"])
    require(count in (4, 16), "workers")
    workers = records(distributed, "WORKER")
    if count == 4 or workers:  # Older 16-worker traces predate thread telemetry.
        require([int(w["id"]) for w in workers] == list(range(count)), "worker inventory")
        for worker in workers:
            require(int(worker["threads"]) == 1, "single-threaded worker")
            require(int(worker["experts"]) == 40*256//count, "shard size")
    require([int(line.split()[1]) for line in distributed.splitlines()
             if line.startswith("JOIN ")] == list(range(count)), "worker joins")
    checks = records(distributed, "CHECK")
    require(len(checks) == len(ids), "logit checks")
    for item, token in zip(checks, ids):
        require(int(item["got"]) == int(item["ref"]) == token and int(item["bad"]) == 0
                and math.isfinite(float(item["max_abs"])), "logit mismatch")
    runs = records(distributed, "RUN")
    long_run = bool(runs) and int(runs[-1]["decode_n"]) == 64
    reps = [0, 1] if long_run and count == 16 and len(runs) == 2 else [0, 1, 2, 3]
    require([int(row["rep"]) for row in runs] == reps, "repetitions")
    samples = []
    sequence = None
    for r in runs:
        steps = 64 if long_run and int(r["rep"]) else 8
        actual = numbers(r["ids"])
        require(len(actual) == steps+1 and actual[:9] == ids, "greedy sequence")
        require(all(0 <= i < int(prompt["vocab"]) for i in actual), "token range")
        calls = numbers(r["calls"])
        require(len(calls) == count and min(calls) > 0 and sum(calls) == (n+steps)*40*8,
                "remote coverage")
        seconds = float(r["decode_s"])
        prefill = float(r["prefill_s"])
        wait = float(r["wait_s"])
        require(int(r["decode_n"]) == steps and 0 < seconds < math.inf and
                0 < prefill < math.inf and 0 < wait <= seconds, "timings")
        require(math.isclose(float(r["tps"]), steps/seconds, rel_tol=0.0001), "rate")
        if int(r["rep"]):
            if sequence is None:
                sequence = actual
            require(actual == sequence, "non-reproducible sequence")
            samples.append(dict(decode_s=seconds, decode_tokens=steps, prefill_s=prefill, moe_s=wait,
                                tokens_per_s=steps/seconds, calls_including_prompt=calls))
    total = sum(x["decode_s"] for x in samples)
    total_steps = sum(x["decode_tokens"] for x in samples)
    return dict(prompt_ids=numbers(prompt["ids"]), generated_ids=actual,
                logits_per_position=int(prompt["vocab"]), checked_positions=len(checks),
                max_abs=max(float(c["max_abs"]) for c in checks),
                resident=resident, measured_decode_tokens=total_steps, decode_s=total,
                tokens_per_s=total_steps/total,
                median_prefill_s=statistics.median(x["prefill_s"] for x in samples),
                moe_fraction=sum(x["moe_s"] for x in samples)/total, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("distributed", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.reference.read_text(), args.distributed.read_text()),
                     indent=2, allow_nan=False))
