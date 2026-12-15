"""Validate one completed CPU panel and recompute scaling from compact logs."""
import argparse
import json
import math
from pathlib import Path
import re

if __package__:
    from .long_bench import STEPS, plan, require
else:
    from long_bench import STEPS, plan, require

TAGS = ("WORKERS", "OUTPUTS", "WINDOWS", "TOTAL")


def check_latency(ms):
    p50, p95 = ms
    require(0 < p50 <= p95 and math.isfinite(p95), "invalid latency")


def rate(rows):
    return sum(w["tokens"] for w in rows)/sum(w["seconds"] for w in rows)


def report(log):
    events = []
    for line in log.splitlines():
        tag, _, data = line.partition(" ")
        if tag in (*TAGS, "PLAN"):
            events.append((tag, json.loads(data)))
    require(events and events[0][0] == "PLAN", "missing plan")
    panel = events[0][1]
    cpus = panel["budget"]
    jobs = plan(cpus)
    require(panel["rounds"] == STEPS and panel["jobs"] == [list(t) for t in jobs],
            "protocol mismatch")
    require([k for k, _ in events[1:]] == list(TAGS)*len(jobs), "missing or duplicate measurements")
    seen = {}
    summaries = []
    for group, (workers, requests) in enumerate(jobs):
        data = [v for _, v in events[1+4*group:5+4*group]]
        require(all(e["group"] == group for e in data), "group order")
        ranks, outputs, spans = [v["rows"] for v in data[:3]]
        total = data[3]
        require(len(ranks) == workers == total["workers"] and
                len(outputs) == requests == total["requests"] and
                total["tokens"] == STEPS*requests, "counts")
        check_latency(total["ms"])
        assigned = []
        finish = []
        for mask, offset, prefill, decode, cpu_s, major, rss, fused, passes in ranks:
            assigned.extend(mask)
            require(len(mask) == cpus//workers and min(offset, major, fused) >= 0 and
                    min(prefill, decode, cpu_s, rss, passes) > 0, "worker metrics")
            finish.append(offset+decode)
        require(assigned == panel["cpus"][:cpus] and len(set(assigned)) == cpus,
                "thread assignment")
        require(min(r[1] for r in ranks) == 0 and abs(max(finish)-total["seconds"]) < .1,
                "wall time")
        changed = 0
        for i, (prompt, length, masked, unique, peak, diff, digest) in enumerate(outputs, 1):
            require(prompt == i and 0 < length <= 128 and 0 <= masked <= STEPS+1 and
                    1 <= unique <= STEPS and 1 <= peak <= STEPS and unique*peak >= STEPS and
                    re.fullmatch("[0-9a-f]{64}", digest), "output identity")
            original_len, original = seen.setdefault(i, (length, digest))
            require(length == original_len and ((diff is None and digest == original)
                    or (type(diff) is int and 0 <= diff <= STEPS and digest != original)), "divergence")
            changed += int(diff is not None)
        require(len(spans) == 32, "window count")
        for span in spans:
            require(span["tokens"] == 1000*requests and span["seconds"] > 0 and
                    1 <= span["active"] <= workers, "window coverage")
            check_latency(span["ms"])
        require(abs(sum(w["seconds"] for w in spans)-total["seconds"]) < .0001 and
                abs(total["tps"]-total["tokens"]/total["seconds"]) < 1e-6, "throughput")
        quarters = [rate(spans[k:k+8]) for k in range(0, 32, 8)]
        summaries.append(dict(**total, cpus=cpus, threads=cpus//workers,
                              per_request=round(total["tps"]/requests, 5),
                              quarters=[round(q, 5) for q in quarters],
                              change_pct=round(100*(quarters[-1]/quarters[0]-1), 2),
                              changed=changed, masked=sum(r[2] for r in outputs),
                              peak_share=max(r[4] for r in outputs)/STEPS,
                              last_active=spans[-1]["active"]))
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.log.read_text()), indent=2, allow_nan=False))
