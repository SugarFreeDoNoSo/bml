"""Recompute measured throughput and reject instrumentation in timing claims."""
import hashlib
import json
from pathlib import Path

if __package__:
    from .suite_report import summarize_suite
    from .validate import records, require, numbers
else:
    from suite_report import summarize_suite
    from validate import records, require, numbers

ROOT = Path(__file__).resolve().parents[2]/"openspec"/"changes"
EVIDENCE = ROOT/"optimize-qwen4-bmlx"/"evidence"
HISTORICAL = ROOT/"qwen4-bmlx-16"/"ids"/"ids.txt"


def identities(log):
    return [(int(r["id"]), int(r["prompt_id"]), numbers(r["ids"])) for r in records(log,"LANE")]


def measure(log, threads, historical):
    cases = summarize_suite(log)
    require(len(cases)>=4 and all((row["lanes"],row["threads"],row["chunk"],row["first"],
            row["reuse"],row["fixed"],row["grouped"],row["steps_per_lane"]) ==
            (2,threads,8,1,1,1,1,[length,length]) for row,length in zip(cases,[8,64,64,64])),
            "unmatched cases")
    data = identities(log)[:8]
    require(sum(len(x) for _,_,x in data)==408, "output coverage")
    warm = cases[1:4]
    dt = sum(x["decode_s"] for x in warm)
    pre = sum(x["prefill_s"] for x in warm)
    return dict(ids_sha256=hashlib.sha256(json.dumps(data,separators=(",",":")).encode()).hexdigest(),
                same_ids_as_historical=data==identities(historical), decode_s=dt, prefill_s=pre,
                decode_tps=384/dt, with_prefill_tps=390/(dt+pre),
                p95_steps_ms=[c["p95_step_ms"] for c in warm],
                rss_high_kib=max(c["peak_rss_kib"] for c in warm),
                major=sum(c["major_faults"] for c in warm),
                cpu_s=sum(c["decode_s"]*c["cpu_cores"] for c in warm),
                request_bytes=sum(c["request_bytes"] for c in warm),
                response_bytes=0 if records(log,"BANK") else 384*320*8224)


def pair(clean, profile, threads, ref):
    a,b = [measure(text,threads,ref) for text in (clean,profile)]
    require(a["ids_sha256"]==b["ids_sha256"], "perturbed output")
    overhead = b["decode_s"]/a["decode_s"]-1
    return dict(uninstrumented=a, diagnostic=b, overhead=overhead, comparative_profile=overhead<.03)


if __name__=="__main__":
    ref = HISTORICAL.read_text()
    report = {}
    for n in (2,4):
        paths = [EVIDENCE/f"{prefix}-{n}.txt" for prefix in ("timed","prof")]
        if all(p.exists() for p in paths):
            report[f"local-{n}"] = pair(paths[0].read_text(),paths[1].read_text(),n,ref)
    for n in (4,16):
        path = EVIDENCE/f"distributed-{n}.txt"
        if path.exists():
            report[f"dist-{n}"] = measure(path.read_text(),2,ref)
    require(report,"no complete runs")
    print(json.dumps(report,indent=2,allow_nan=False))
