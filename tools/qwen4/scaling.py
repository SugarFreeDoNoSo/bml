"""Validate controlled schedules. Use the parent clock for replica throughput."""
import json
import math
from pathlib import Path

if __package__:
    from .service_report import parse, percentile
    from .service_matrix import TRACES
    from .validate import records, require
else:
    from service_report import parse, percentile
    from service_matrix import TRACES
    from validate import records, require


def cuts(report):
    groups = report["groups"]
    require(groups and all(g["rows"]>0 and 0<g["total"]<math.inf for g in groups), "batches")
    for group in groups:
        a,b,c = (group["stage1"][str(k)] for k in (16,20,24))
        require(0<a<b<c<group["total"], "misordered boundary")
    result = {}
    for phase in ("prefill","decode"):
        rows = [g for g in groups if (g["step"]>0)==(phase=="decode")]
        require(rows, "missing phase")
        total = sum(g["total"] for g in rows)
        result[phase] = {}
        for k in ("16","20","24"):
            first = sum(g["stage1"][k] for g in rows)
            second = total-first
            result[phase][k] = dict(first_s=first, second_s=second, first_fraction=first/total,
                                     ideal_ceiling=total/max(first,second))
    return result


def signature(rows):
    return [(r["prompt"],r["status"],r["ids"]) for r in rows]


def outcomes(trial, workload):
    rows = trial["rows"]
    require([r["prompt"] for r in rows]==[v[1] for v in workload], "arrival schedule")
    completed = [r for r in rows if r["status"] in ("limit","eog")]
    require(completed,"nothing served")
    return dict(chunk=trial["chunk"],finished=len(completed),
                rejected=sum(r["status"]=="rejected" for r in rows),
                cancelled=sum(r["status"]=="cancelled" for r in rows),
                timeout=sum(r["status"]=="timeout" for r in rows),
                ids_s=trial["completed_tokens_per_s"],wall_s=trial["wall_s"],
                max_queue_s=max(r["queue_s"] for r in completed),
                ttft_p95_s=percentile([r["ttft_s"] for r in completed],.95),
                worst_request_p95_s=max((r["p95_s"] for r in completed if r["p95_s"] is not None),default=None))


def analyze(folder):
    def logs(i,j=0):
        return parse((folder/f"fork-{i}-{j}.log").read_text())
    groups = records((folder/"matrix.txt").read_text(),"REPLICAS")
    require([int(g["group"]) for g in groups]==list(range(len(groups))) and len(groups)>=17,
            "group sequence")
    def ok(i):
        g=groups[i]
        require(int(g["n"])==(2 if i==8 else 1) and 0<float(g["seconds"])<math.inf, "replicas")
        return g["ok"]=="1"
    require(all(ok(i) for i in (7,8,9,10,13)),"missing control")
    report = {"replicas":[],"arrivals":{},"cache":[]}
    for i in (7,8):
        rows = []
        for j in range(int(groups[i]["n"])):
            trial, = logs(i,j)
            require(trial["slots"]==1 and trial["threads"]==(4 if i==7 else 2), "cores")
            rows.extend(trial["rows"])
        require([r["prompt"] for r in rows]==[1,2] and all(r["status"]=="limit"
                and len(r["ids"])==24 for r in rows), "replica workload")
        if i==7:
            baseline=signature(rows)
        wall = float(groups[i]["seconds"])
        report["replicas"].append(dict(n=i-6,wall_s=wall,ids_s=48/wall,
            same_ids=signature(rows)==baseline, ttft_s=[r["ttft_s"] for r in rows]))
    arrivals = logs(9)
    require(len(arrivals)==12,"arrival coverage")
    for j,name in enumerate(("simultaneous","staggered","burst")):
        trials=arrivals[j::3]
        require([t["chunk"] for t in trials]==[4,8,16,32],"prefill matrix")
        report["arrivals"][name]=[outcomes(t,TRACES[name]) for t in trials]
    for start,budgets in ((10,(0,128,512)),(13,(0,32,128,512))):
        for i,mib in enumerate(budgets,start):
            if not ok(i):
                report["cache"].append(dict(group=i,failed=True))
                continue
            t, = logs(i)
            rows=t["rows"]
            require(t["cache_mib"]==mib and [r["prompt"] for r in rows]==
                    ([1,1,1,1] if start==10 else [1,1,2,3,1]),"cache workload")
            if i==start:
                baseline=signature(rows)
                require(t["hits"]==0,"control with cache")
            report["cache"].append(dict(group=i,mib=mib,wall_s=t["wall_s"],hits=t["hits"],
                evicted=t["evictions"],bytes=t["cache_bytes"],same_responses=signature(rows)==baseline,
                same_first=signature(rows)[0]==baseline[0],
                statuses=[r["status"] for r in rows]))
    if ok(5):
        report["cuts"]=cuts(json.loads((folder/"cuts.json").read_text()))
    return report


if __name__=="__main__":
    folder=Path(__file__).resolve().parents[2]/"openspec/changes/optimize-qwen4-bmlx/evidence"
    print(json.dumps(analyze(folder),indent=2,allow_nan=False))
