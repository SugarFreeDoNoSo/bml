"""Validate the closed-cohort trace and compute aggregate and per-lane throughput."""
import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from .validate import fields, numbers, records, require, single
else:
    from validate import fields, numbers, records, require, single


def summarize_suite(log, *, fusion_panel=False):
    require(not records(log, "REPLAY"), "diagnostic replay has no throughput")
    require(log.strip().endswith("COMPLETE"), "unfinished suite")
    resident = single(log, "RESIDENT")
    count = int(resident["nodes"])
    workers = records(log, "WORKER")
    transfers = records(log, "TRANSFER")
    shared = count == 1
    envelopes = 0
    if records(log, "BUNDLES"):
        bundle = single(log, "BUNDLES")
        maximum, envelopes, largest = (int(bundle[k]) for k in ("cap", "count", "largest"))
        require(not shared and transfers and maximum == 256*1024*1024 and
                64 < largest <= maximum and envelopes >= count, "bundle bounds")
    direct = bool(records(log, "S3") or records(log, "FETCH"))
    if direct:
        source = single(log, "S3")
        fetches = records(log, "FETCH")
        envelopes = int(source["objects"])
        require(not shared and not records(log, "BUNDLES") and
                source["coordinator_weight_bytes"] == "0" and
                re.fullmatch("[0-9a-f]{64}", source["manifest"]) and
                [int(r["id"]) for r in fetches] == list(range(count)), "S3 inventory")
        for item in fetches:
            require(0 < float(item["get_s"]) <= float(item["seconds"]) <=
                    float(resident["seconds"])+0.0001 < math.inf and
                    int(item["records"]) >= 30720//count and
                    0 < int(item["bytes"]) <= int(item["objects"])*268435456,
                    "S3 worker metrics")
        require(sum(int(f["objects"]) for f in fetches) == envelopes and
                sum(int(f["bytes"]) for f in fetches) == int(source["bytes"]) and
                max(int(f["bytes"]) for f in fetches) == int(resident["max_bytes"]),
                "S3 totals")
    if transfers or shared or direct:
        transfer = single(log, "TRANSFER")
        cap, frames, size = (int(transfer[k]) for k in ("cap", "frames", "payload"))
        mode = "s3" if direct else "shared" if shared else "tcp"
        require(size > 0 and transfer["mode"] == mode, "transport")
        if shared:
            require(cap == frames == 0 and int(resident["bytes"]) == size and
                    not workers and not records(log, "JOIN"), "shared inventory")
        elif direct:
            require(cap == 1048576 and frames == sum(int(r["records"]) for r in fetches)
                    and size+32*(frames+envelopes) == int(source["bytes"]), "S3 bytes")
        else:
            require(cap in (24576, 262144, 1048576) and frames >= 30720 and
                    frames*(cap-32) >= size and
                    size+32*(frames+envelopes) == count*int(resident["max_bytes"]),
                    "weight transfer")
            if envelopes:
                require(cap == 1048576 and envelopes <= frames and
                        envelopes*(largest-32) >= size+32*frames, "bundle coverage")
    if not shared:
        require(count in (4, 16), "worker count")
        require([int(w["id"]) for w in workers] == list(range(count)), "worker inventory")
        require(all(int(w["threads"]) == 1 and int(w["experts"])*count == 10240
                    for w in workers), "worker layout")
    vocab = int(single(log, "PROMPT")["vocab"])
    activation_bytes = 8192
    if records(log, "CODEC"):
        require(direct and single(log,"CODEC") == {"input":"q8_k", "bytes":"2336"}, "input codec")
        activation_bytes = 2336
    cases = []
    for raw in log.splitlines():
        kind = raw.split(" ", 1)[0]
        if kind not in ("BEGIN", "MEASURE", "LANE", "WINDOW", "COVER"):
            continue
        row = fields(raw)
        index = int(row["id"])
        if kind == "BEGIN":
            require(index == len(cases), "case order")
            cases.append(dict(config={k: int(v) for k, v in row.items()}, lanes=[], windows=[]))
            continue
        require(cases and index == len(cases)-1, "unexpected record")
        case = cases[-1]
        if kind == "COVER":
            require("coverage" not in case and "measurement" not in case, "duplicate or late coverage")
            case["coverage"] = row
        elif kind == "WINDOW":
            require("measurement" not in case, "late window")
            case["windows"].append(row)
        elif kind == "MEASURE":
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
        extended = fusion_panel and shared and first == 1 and width == 8
        require(m and (extended or (1 <= width <= 4 and 0 <= first <= 5-width)) and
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
        projected = prompt
        if "coverage" in case:
            cov = case["coverage"]
            require(cov["output"] in ("auxiliary", "selective"), "output policy")
            projected = width if cov["output"] == "selective" else sum(
                (int(lane["input"])+cfg["chunk"]-1)//cfg["chunk"] for lane in lanes)
            require(int(cov["projected"]) == projected and
                    numbers(cov["rows"]) == [prompt+n]*39+[projected+n], "layer coverage")
        calls = numbers(m["calls"])
        require(len(calls) == (cfg["threads"] if shared else count) and
                min(calls) > 0 and sum(calls) == 320*(prompt+n)-8*(prompt-projected),
                "expert coverage")
        saved = int(m["avoided"])
        require(0 <= saved <= cfg["reuse"]*n*40*7, "activation accounting")
        dt, pre, wait, cpu, p50, p95 = (float(m[k]) for k in
            ("decode_s", "prefill_s", "moe_s", "cpu_s", "p50_s", "p95_s"))
        require((wait == 0 if shared else 0 < wait <= dt) and
                0 < dt < math.inf and 0 < pre < math.inf and 0 < cpu < math.inf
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
                            moe_fraction=None if shared else wait/dt, cpu_cores=cpu/dt,
                            major_faults=int(m["major"]), peak_rss_kib=int(m["rss_kib"]),
                            avoided_bytes=saved*8192, comparisons=matches))
        if "coverage" in case:
            results[-1].update(output=case["coverage"]["output"], projected=projected)
        if direct:
            results[-1].update(transport="tcp", weight_source="s3")
        elif transfers:
            results[-1]["transport"] = transfer["mode"]
        if shared or "grouped" in cfg or "requests" in m or case["windows"]:
            grouped, fixed = cfg["grouped"], cfg["fixed"]
            require(grouped in (0, 1) and fixed in (0, 1) and
                    (not grouped or cfg["reuse"]), "protocol flags")
            masked = [int(l["masked"]) for l in lanes]
            require(all(0 <= x <= fixed*(k+1) for x, k in zip(masked, lengths)),
                    "masked stops")
            require(grouped or activation_bytes == 8192, "ungrouped codec")
            if fixed:
                require(min(lengths) == limit and all(l["eog"] == "0" for l in lanes),
                        "fixed decode length")
            requests = int(m["requests"])
            evaluations = n*320
            activations = evaluations - saved
            if shared:
                require(saved == requests == 0, "unexpected local traffic")
            else:
                require((grouped and (activations+1)//2 <= requests <= activations) or
                        (not grouped and requests == evaluations), "request count")
            windows = []
            for i, w in enumerate(case["windows"], 1):
                end, seconds = i*256, float(w["seconds"])
                size = sum(max(0, min(k, end)-(end-256)) for k in lengths)
                require(int(w["step"]) == end and int(w["tokens"]) == size and
                        0 < seconds < math.inf, "window data")
                windows.append(dict(step=end, tokens=size, seconds=seconds, tps=size/seconds))
            require(len(windows) == max(lengths)//256, "missing window")
            covered = sum(w["seconds"] for w in windows)
            require(covered <= dt+0.0001 and
                    (max(lengths) % 256 or abs(covered-dt) < 0.02), "window time")
            results[-1].update(masked_stops=masked, requests=requests, evaluations=evaluations,
                               request_bytes=0 if shared else (
                                   32*requests + 8*grouped*evaluations + activation_bytes*activations),
                               windows=windows)
    if records(log, "DAG"):
        dag = single(log, "DAG")
        peer = single(log, "PEER")
        if dag.get("protocol") == "2":
            pair = dag["stage"] in ("1", "2")
            require(pair or dag["stage"] == "3", "DAG stage")
            expected = sum(1+k for case in results for k in case["steps_per_lane"]) if pair else 0
            # One ACK per physical graph plus fixed-length EOG diagnostics once per trial.
            rounds = int(peer["rounds"])
            stats = sum(c["lanes"]*4 for c in results if c["fixed"]) if pair else 0
            require((rounds > 0 if pair else rounds == 0) and
                    peer.get("logits") == "0" and peer.get("ids") == str(expected) and
                    peer.get("id_bytes") == str(4*expected) and
                    peer.get("ack_stats_bytes") == str(rounds*(48+4*count)+stats),
                    "peer token accounting")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_suite(args.trace.read_text()), indent=2, allow_nan=False))
