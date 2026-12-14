"""Compare six controlled cases and preserve platform and cost distinctions."""
from pathlib import Path
import json
import hashlib
if __package__:
    from .validate import records, numbers, require
    from .suite_report import summarize_suite
else:
    from validate import records, numbers, require
    from suite_report import summarize_suite


def cases(log):
    data = summarize_suite(log)
    result = {}
    local = int(records(log,"RESIDENT")[0]["nodes"])==1
    for row in data:
        if row["steps"]!=8:
            continue
        threads, width = row["threads"],row["lanes"]
        require(row["fixed"]==1 and row["first"]==1 and row["chunk"]==8 and
                row["steps_per_lane"]==[8]*width,"matched short case")
        ids = [numbers(r["ids"]) for r in records(log,"LANE") if int(r["id"])==row["id"]]
        key = f"threads{threads}-batch{width}"
        if key in result:
            require(result[key]["ids"]==ids, "duplicate workload drift")
        result[key] = dict(ids=ids, decode_tps=row["aggregate_tps"],
            elapsed=row["prefill_s"]+row["decode_s"], p95_ms=row["p95_step_ms"],
            peak_rss_kib=row["peak_rss_kib"],major=row["major_faults"],
            cpu_cores=row["cpu_cores"], prefill_s=row["prefill_s"], decode_s=row["decode_s"],
            steps=sum(row["steps_per_lane"]), request_bytes=row["request_bytes"],
            reply_bytes=0 if local else 8224*row["evaluations"])
    require(set(result)=={f"threads{t}-batch{b}" for t in (2,4) for b in (1,2,4)}, "placement coverage")
    return result


def compare(variants, reference):
    baseline = cases(variants[reference][0])
    report = {}
    for name,(log,rate) in variants.items():
        rows = cases(log)
        require(0<rate<float("inf"),"placement rate")
        for k,row in rows.items():
            row["same_ids"] = row["ids"]==baseline[k]["ids"]
            row["output_sha256"] = hashlib.sha256(json.dumps(row.pop("ids")).encode()).hexdigest()
            row["case_usd"] = rate*row["elapsed"]/3600
        report[name] = dict(usd_h=rate,cases=rows,
                            cohort_usd=sum(row["case_usd"] for row in rows.values()),
                            graph_peak_kib=max(row["peak_rss_kib"] for row in rows.values()),
                            worker_peaks_at_load_kib=[int(w["rss_kib"]) for w in records(log,"WORKER")])
    return report


if __name__=="__main__":
    root = Path(__file__).resolve().parents[2]/"openspec/changes/optimize-qwen4-bmlx/evidence"
    host = .09576+.005+27/730
    task = .04048*4+.004445*30+.005+.000111*45
    routes = {"source":host, "tcp":task, "resident":task}
    for n in (4,16):
        routes[f"distributed-{n}"] = host+.04048*4+.004445*32+(.005+.000111)*n
    logs = {name:((root/(name+".txt")).read_text(),cost) for name,cost in routes.items()}
    print(json.dumps(compare(logs,"source"),indent=2,allow_nan=False))
