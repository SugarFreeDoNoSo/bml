"""Exclusive scheduler callback spans and uncovered time per graph process."""
from collections import Counter
import math
import json
from pathlib import Path
import sys
if __package__:
    from .validate import require
else:
    from validate import require


def summarize(lines):
    times, counts = Counter(), Counter()
    batches, selections = [], []
    last = 0.
    pending = []
    closed = False
    for line in lines:
        require(not closed, "data after footer")
        fields = line.split()
        if fields == ["COMPLETE"]:
            closed = True
            continue
        key = tuple(map(int, fields[1:4]))
        start, end = map(float, fields[4:6])
        require(0 <= start <= end < math.inf, "invalid event interval")
        if fields[0] == "SELECT":
            require(not pending and len(fields)==8 and batches and key==batches[-1]["key"]
                    and start>=last, "selection outside batch order")
            lane,position=map(int,fields[6:])
            require(0<=lane<4 and position==batches[-1]["step"] and position>=0,"selection position")
            selections.append(dict(key=key,lane=lane,position=position,start=start,end=end))
            last=end
            continue
        if fields[0] == "OP":
            require(len(fields) >= 8, "short op")
            pending.append((key, start, end, fields[6]))
            continue
        require(fields[0] == "BATCH" and len(fields) == 13 and pending, "missing batch")
        require(start>=last,"batch overlap")
        last=end
        cursor, covered = start, 0
        for event, a, b, op in pending:
            require(event == key and cursor <= a <= b <= end, "overlap or wrong batch")
            cursor = b
            times[op] += b-a
            counts[op] += 1
            covered += b-a
        pending.clear()
        batches.append(dict(key=key, start=start, end=end, seconds=end-start, attributed=covered,
                            step=int(fields[6]), rows=int(fields[7]), sequence=int(fields[8]),
                            cpu_s=float(fields[9]), minor=int(fields[10]), major=int(fields[11]),
                            rss_kib=int(fields[12])))
    require(closed and batches and not pending, "incomplete profile")
    wall = sum(b["seconds"] for b in batches)
    return dict(batch_s=wall, uncovered_s=wall-sum(times.values()), by_op_s=dict(times.most_common()),
                calls=dict(counts), batches=batches, selections=selections,
                selection_or_id_wait_s=sum(row["end"]-row["start"] for row in selections))


def pair(front, back):
    """Only for the two child processes of stages.py sharing one steady clock."""
    a,b=front["batches"],back["batches"]
    require(a and len(a)==len(b),"stage coverage")
    spans=[]
    for x,y in zip(a,b):
        require(x["key"][0]==1 and y["key"][0]==2 and x["key"][1:]==y["key"][1:] and
                all(x[k]==y[k] for k in ("step","rows","sequence")), "stage identity")
        common=min(x["end"],y["end"])-max(x["start"],y["start"])
        require(common>=0,"stage clock or ordering")
        spans.append(dict(trial=x["key"][1],batch=x["key"][2],step=x["step"],rows=x["rows"],
                          overlap_s=common,union_s=x["seconds"]+y["seconds"]-common))
    def ids(p):
        return [(s["key"][1:],s["lane"],s["position"]) for s in p["selections"]]
    selected=ids(front)
    counts=Counter(key for key,lane,step in selected)
    for batch in a:
        expected=batch["rows"] if batch["step"]>0 else int(batch["step"]==0)
        require(counts[batch["key"][1:]]==expected, "selected row count")
    require(selected and selected==ids(back) and len(set(selected))==len(selected),"selection mismatch")
    return dict(spans=spans,overlap_s=sum(s["overlap_s"] for s in spans),
                union_s=sum(s["union_s"] for s in spans),id_bytes=4*len(selected),
                front_id_wait_s=front["selection_or_id_wait_s"],
                back_select_and_send_s=back["selection_or_id_wait_s"])


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as src:
        report=summarize(src)
    if len(sys.argv)==3:
        with Path(sys.argv[2]).open() as second:
            report=pair(report,summarize(second))
    print(json.dumps(report, indent=2, allow_nan=False))
