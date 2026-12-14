"""Validate the closed-cohort trace and compute aggregate and per-lane throughput."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .validate import fields, numbers, records, require, single
else:
    from validate import fields, numbers, records, require, single


def summarize_suite(log):
    require(log.strip().endswith("COMPLETE"), "unfinished suite")
    count = int(single(log, "RESIDENT")["nodes"])
    require(count in (4, 16), "worker count")
    workers = records(log, "WORKER")
    require([int(w["id"]) for w in workers] == list(range(count)), "worker inventory")
    require(all(int(w["threads"]) == 1 and int(w["experts"])*count == 10240
                for w in workers), "worker layout")
    vocab = int(single(log, "PROMPT")["vocab"])
    cases = []
    for raw in log.splitlines():
        kind = raw.split(" ", 1)[0]
        if kind not in ("BEGIN", "MEASURE", "LANE"):
            continue
        row = fields(raw)
        index = int(row["id"])
        if kind == "BEGIN":
            require(index == len(cases), "case order")
            cases.append(dict(config={k: int(v) for k, v in row.items()}, lanes=[]))
            continue
        require(cases and index == len(cases)-1, "unexpected record")
        case = cases[-1]
        if kind == "MEASURE":
            require("measurement" not in case, "duplicate measurement")
            case["measurement"] = row
        else:
            require("measurement" in case, "lane before measurement")
            case["lanes"].append(row)
    require(cases, "no cases")
    serial = {}
    results = []
    for case in cases:
        cfg = case["config"]
        m = case.get("measurement")
        lanes = case["lanes"]
        first, width, limit = cfg["first"], cfg["lanes"], cfg["steps"]
        require(m and 1 <= width <= 4 and 0 <= first <= 5-width and
                1 <= limit <= 2048 and 1 <= cfg["chunk"] <= 32 and
                1 <= cfg["threads"] <= 16 and cfg["reuse"] in (0, 1), "invalid case")
        require([int(l["prompt_id"]) for l in lanes] == list(range(first, first+width)),
                "sequence inventory")
        seqs = [numbers(l["ids"]) for l in lanes]
        lengths = [len(ids)-1 for ids in seqs]
        for l, ids in zip(lanes, seqs):
            require(0 < int(l["input"]) <= 128 and all(0 <= v < vocab for v in ids),
                    "token range")
            require(l["eog"] in ("0", "1") and 1 < len(ids) <= limit+1 and
                    (len(ids) == limit+1 or l["eog"] == "1"), "early stop")
        n = sum(lengths)
        prompt = sum(int(l["input"]) for l in lanes)
        require(int(m["decode_n"]) == n and int(m["prompt"]) == prompt and
                int(m["rounds"]) == max(lengths) and int(m["full"]) == min(lengths),
                "step coverage")
        calls = numbers(m["calls"])
        require(len(calls) == count and min(calls) > 0 and sum(calls) == 320*(prompt+n),
                "expert coverage")
        saved = int(m["avoided"])
        require(0 <= saved <= cfg["reuse"]*n*40*7, "activation accounting")
        dt, pre, wait, cpu, p50, p95 = (float(m[k]) for k in
            ("decode_s", "prefill_s", "moe_s", "cpu_s", "p50_s", "p95_s"))
        require(0 < wait <= dt < math.inf and 0 < pre < math.inf and 0 < cpu < math.inf
                and 0 < p50 <= p95 <= dt, "timings")
        matches = []
        for s, ids in enumerate(seqs, first):
            if s in serial:
                ref = serial[s]
                span = min(len(ids), len(ref))
                common = next((i for i in range(span) if ids[i] != ref[i]), span)
                matches.append(dict(prompt=s, compared=span, common_prefix=common))
            if width == 1 and len(ids) > len(serial.get(s, [])):
                serial[s] = ids
        results.append(dict(**cfg, prefill_s=pre, decode_s=dt, steps_per_lane=lengths,
                            eog=[bool(int(l["eog"])) for l in lanes],
                            aggregate_tps=n/dt, per_lane_tps=[k/dt for k in lengths],
                            tokens_per_s_including_prompt=(n+width)/(dt+pre),
                            p50_step_ms=1000*p50, p95_step_ms=1000*p95,
                            moe_fraction=wait/dt, cpu_cores=cpu/dt,
                            major_faults=int(m["major"]), peak_rss_kib=int(m["rss_kib"]),
                            avoided_bytes=saved*8192, comparisons=matches))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_suite(args.trace.read_text()), indent=2, allow_nan=False))
