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
    batches = []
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
        if fields[0] == "OP":
            require(len(fields) >= 8, "short op")
            pending.append((key, start, end, fields[6]))
            continue
        require(fields[0] == "BATCH" and len(fields) == 13 and pending, "missing batch")
        cursor, covered = start, 0
        for event, a, b, op in pending:
            require(event == key and cursor <= a <= b <= end, "overlap or wrong batch")
            cursor = b
            times[op] += b-a
            counts[op] += 1
            covered += b-a
        pending.clear()
        batches.append(dict(key=key, seconds=end-start, attributed=covered,
                            step=int(fields[6]), rows=int(fields[7]), sequence=int(fields[8]),
                            cpu_s=float(fields[9]), minor=int(fields[10]), major=int(fields[11]),
                            rss_kib=int(fields[12])))
    require(closed and batches and not pending, "incomplete profile")
    wall = sum(b["seconds"] for b in batches)
    return dict(batch_s=wall, uncovered_s=wall-sum(times.values()), by_op_s=dict(times.most_common()),
                calls=dict(counts), batches=batches)


if __name__ == "__main__":
    with Path(sys.argv[1]).open() as src:
        print(json.dumps(summarize(src), indent=2, allow_nan=False))
