"""Metrics from one continuous-admission experiment. Seconds, nearest rank."""
import json
import math
from pathlib import Path
import sys

if __package__:
    from .validate import fields, require
else:
    from validate import fields, require


def percentile(values, p):
    return sorted(values)[math.ceil(len(values)*p)-1] if values else None


def parse(text, vocab=248320):
    require(text.strip().endswith("COMPLETE"), "unfinished run")
    results = []
    for line in text.splitlines():
        if line.startswith("SERVICE "):
            row = fields(line)
            require(int(row["trial"]) == len(results), "trial order")
            wall = float(row["seconds"])
            slots = int(row["slots"])
            require(0 < wall < math.inf and 0 < slots <= 4, "header")
            current = dict(trial=len(results), wall_s=wall, slots=slots, requests=int(row["requests"]),
                           chunk=int(row["chunk"]), threads=int(row["threads"]), cache_mib=int(row["budget"]),
                           hits=int(row["hits"]), cache_bytes=int(row["cache_bytes"]),
                           evictions=int(row["evictions"]), rows=[])
            require(0 <= current["cache_bytes"] <= current["cache_mib"] << 20 and
                    0 <= current["hits"] <= current["requests"], "cache")
            results.append(current)
            tickets = set()
        if not line.startswith("RESPONSE "):
            continue
        require(results, "no trial")
        row = fields(line)
        req, lane, generation, limit = (int(row[k]) for k in ("id","slot","generation","limit"))
        arrival, admit = float(row["arrival"]), float(row["admit"])
        status = row["result"]
        ids = [int(i) for i in row["ids"].rstrip(",").split(",")] if row["ids"] else []
        times = [float(i) for i in row["times"].rstrip(",").split(",")] if row["times"] else []
        require(req == len(current["rows"]) and 0 <= arrival <= wall and
                status in ("cancelled","timeout","rejected","eog","limit"), "request")
        require(len(ids) == len(times) <= limit and all(0 <= t < vocab for t in ids), "tokens")
        if lane < 0:
            require((lane,generation,admit) == (-1,0,-1) and not ids and
                    status in ("cancelled","timeout","rejected"), "unadmitted")
        else:
            require(lane < slots and generation >= 1 and (lane,generation) not in tickets and
                    arrival <= admit <= wall and all(admit <= t <= wall for t in times) and
                    status in ("cancelled","eog","limit"), "slot or time")
            tickets.add((lane,generation))
        require(status != "limit" or len(ids) == limit, "incomplete limit")
        require(status != "eog" or ids, "empty eog")
        gaps = [b-a for a,b in zip(times,times[1:])]
        require(all(d > 0 for d in gaps), "token order")
        current["rows"].append(dict(id=req, prompt=int(row["prompt"]), slot=lane, generation=generation,
            status=status, ids=ids, queue_s=None if lane<0 else admit-arrival,
            ttft_s=times[0]-arrival if ids else None, p50_s=percentile(gaps,.5),
            p95_s=percentile(gaps,.95), p99_s=percentile(gaps,.99)))
    require(results, "no service")
    for item in results:
        rows = item["rows"]
        require(0 < len(rows) == item["requests"], "missing responses")
        done = [r for r in rows if r["status"] in ("limit","eog")]
        item.update(finished=len(done), finished_per_h=3600*len(done)/item["wall_s"],
                    completed_tokens_per_s=sum(len(r["ids"]) for r in done)/item["wall_s"])
    return results


if __name__ == "__main__":
    print(json.dumps(parse(Path(sys.argv[1]).read_text()), indent=2, allow_nan=False))
