"""Measure fixed work on disjoint CPU sets with a single resident expert bank."""
from collections import Counter
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

if __package__:
    from .l1_bench import CONTROL, SRC, available
else:
    from l1_bench import CONTROL, SRC, available

# (processes, requests). Per-process threads are budget/processes.
def plan(budget):
    if budget not in (4, 8, 16):
        raise ValueError("expected 4, 8 or 16 CPUs")
    base = budget//4
    return ((base, base), (base, 2*base), (base, budget), (2*base, budget), (budget, budget))


BUDGET = int(os.getenv("BMLX_PANEL_CPUS", "16"))
PLAN = plan(BUDGET)
STEPS = 32_000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def emit(tag, **data):
    print(tag, json.dumps(data, separators=(",", ":"), allow_nan=False), flush=True)


def fields(line):
    return dict(v.split("=", 1) for v in line.split()[1:])


def unique(rows, tag):
    row, = [line for line in rows if line.startswith(tag+" ")]
    return fields(row)


def numbers(s):
    return [int(x) for x in s.rstrip(",").split(",")]


def clock(rows):
    origin, = [float(r.split()[1]) for r in rows if r.startswith("ORIGIN ")]
    require(isfinite(origin) and origin > 0, "invalid worker origin")
    timestamps = [origin]
    for row in rows:
        if row.startswith("LAP "):
            _, end, *times = row.split()
            require(len(times) == 32 and int(end) == len(timestamps)+31, "missing timestamps")
            for t in times:
                stamp = origin+float(t)
                require(isfinite(stamp) and stamp > timestamps[-1], "nonmonotonic lap")
                timestamps.append(stamp)
    require(len(timestamps) <= STEPS+1, "extra rounds")
    return timestamps


def quantiles(lat):
    seq = sorted(lat)
    return [round(seq[(p*len(seq)-1)//100]*1000, 3) for p in (50, 95)]


def windows(clocks, lanes, size=1000):
    """Sort actual delivery events. Do not sum rates or align unequal token positions."""
    n = len(clocks)
    require(all(len(c) == len(clocks[0]) for c in clocks), "unequal workers")
    events = sorted((end, end-start, rank) for rank, c in enumerate(clocks)
                    for start, end in zip(c, c[1:]))
    last = min(c[0] for c in clocks)
    for start in range(0, len(events), size*n):
        chunk = events[start:start+size*n]
        elapsed = chunk[-1][0]-last
        require(elapsed > 0, "zero duration")
        yield dict(tokens=len(chunk)*lanes, seconds=round(elapsed, 6),
                   ms=quantiles(dt for _, dt, _ in chunk),
                   active=len({rank for _, _, rank in chunk}))
        last = chunk[-1][0]


def identity(row, expected, history):
    data = fields(row)
    ids = numbers(data["ids"])
    require(int(data["prompt_id"]) == expected and int(data["input"]) > 0 and
            data["eog"] == "0" and len(ids) == STEPS+1 and min(ids) >= 0 and
            0 <= int(data["masked"]) <= len(ids), "incomplete lane")
    original = history.setdefault(expected, ids)
    diff = next((i for i, (a, b) in enumerate(zip(ids, original)) if a != b), None)
    counts = Counter(ids[1:])
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
    return [expected, int(data["input"]), int(data["masked"]), len(counts),
            max(counts.values()), diff, digest]


def finish(group, workers, requests, logs, history):
    lanes = requests//workers
    clocks = [clock(rows) for rows in logs]
    require(len(logs) == workers and all(len(c) == STEPS+1 for c in clocks), "short clock")
    cpus, outputs, records = set(), [], []
    for i, rows in enumerate(logs):
        require(rows[-1] == "COMPLETE", "worker failed")
        pin = unique(rows, "PIN")
        mask = numbers(pin["cpus"])
        require(int(pin["rank"]) == i and len(mask) == len(set(mask)) == BUDGET//workers
                and not cpus.intersection(mask), "overlapping CPU allocation")
        cpus.update(mask)
        b = unique(rows, "BEGIN")
        require([int(b[k]) for k in ("first", "lanes", "threads", "steps", "fixed")] ==
                [1+i*lanes, lanes, BUDGET//workers, STEPS, 1], "wrong shape")
        require("KERNEL select=portable share_input=1" in rows, "kernel")
        m = unique(rows, "MEASURE")
        f = unique(rows, "FUSION phase=decode")
        require(int(m["full"]) == int(m["rounds"]) == STEPS and
                int(m["decode_n"]) == lanes*STEPS and f["cap"] == "4" and f["serial"] == "0"
                and int(f["evaluations"]) == sum(numbers(f["work"])) == 320*lanes*STEPS
                and abs(float(m["decode_s"])-(clocks[i][-1]-clocks[i][0])) < .1,
                "coverage")
        seqs = [r for r in rows if r.startswith("LANE ")]
        require(len(seqs) == lanes, "missing request")
        for j, seq in enumerate(seqs):
            outputs.append(identity(seq, i*lanes+j+1, history))
        records.append([mask, round(clocks[i][0]-min(c[0] for c in clocks), 6),
                        *[float(m[k]) for k in ("prefill_s", "decode_s", "cpu_s")],
                        int(m["major"]), int(m["rss_kib"]), int(f["fused"]), int(f["passes"])])
    bins = list(windows(clocks, lanes))
    wall = max(c[-1] for c in clocks)-min(c[0] for c in clocks)
    require(sum(w["tokens"] for w in bins) == STEPS*requests and
            abs(sum(w["seconds"] for w in bins)-wall) < .0001, "window accounting")
    emit("WORKERS", group=group, rows=records)
    emit("OUTPUTS", group=group, rows=outputs)
    emit("WINDOWS", group=group, rows=bins)
    emit("TOTAL", group=group, workers=workers, requests=requests, tokens=STEPS*requests,
         seconds=round(wall, 6), tps=round(STEPS*requests/wall, 6),
         ms=quantiles(b-a for c in clocks for a, b in zip(c, c[1:])))


def read_workers(group, workers):
    logs = []
    for rank in range(workers):
        path = Path(f"fork-{group}-{rank}.log")
        if not path.is_file():
            return []
        # A child can be in the middle of a long LANE line.
        logs.append(path.read_text().rsplit("\n", 1)[0].splitlines())
    return logs


def run(command, env):
    history, count, reported = {}, 0, 0
    parent = Path("long.log")
    with parent.open("x") as out, Path("resident.err").open("x") as err, subprocess.Popen(
            command, env=env, stdout=out, stderr=err) as proc:
        while True:
            done = proc.poll() is not None
            rows = parent.read_text().splitlines()
            results = [fields(line) for line in rows if line.startswith("REPLICAS ")]
            while count < len(results):
                r = results[count]
                workers, requests = PLAN[count]
                require((int(r["group"]), int(r["n"]), r["ok"]) == (count, workers, "1"),
                        "failed replica group")
                finish(count, workers, requests, read_workers(count, workers), history)
                count += 1
                reported = 0
            if done:
                require(proc.returncode == 0 and count == len(PLAN) and rows[-1] == "COMPLETE",
                        "incomplete panel")
                return
            if count < len(PLAN):
                workers, requests = PLAN[count]
                logs = read_workers(count, workers)
                if logs and all(any(r.startswith("LAP ") for r in lines) for lines in logs):
                    clocks = [clock(lines) for lines in logs]
                    depth = min(len(c)-1 for c in clocks)
                    if not reported or depth >= (max(0, reported//1000)+1)*1000:
                        since = min(c[0] for c in clocks)
                        now = max(c[-1] for c in clocks)
                        delivered = sum(len(c)-1 for c in clocks)*(requests//workers)
                        emit("PROGRESS_LONG", group=count, steps_min=depth,
                             tokens=delivered, seconds=round(now-since, 4),
                             tps=round(delivered/(now-since), 5))
                        reported = depth
            time.sleep(12)


def main():
    pin = json.loads(CONTROL.read_text())["invariants"]
    build = Path("build.log").read_text()
    available(build)
    require(all(f"FUSED_TEST mixed={v} sizes=8 equal=1" in build.splitlines()
                for v in (0, 1)), "fused parity")
    path = Path("l1.schedule").resolve()
    with path.open("x") as out:
        for workers, requests in PLAN:
            print("long", BUDGET, workers, requests, file=out)
    env = {k: v for k, v in os.environ.items() if not k.startswith("BMLX_")}
    env.update(BMLX_FORK_TEST=str(path), BMLX_SELECT="portable")
    command = [sys.executable, SRC/"resident.py", "./bmlx-stage", "model",
               "--budget", "20401094656", "--core", pin["tokenizer_container_sha256"],
               "--bank", pin["expert_bank"], "--dag", pin["dag_sha256"]]
    emit("PLAN", budget=BUDGET, jobs=PLAN, rounds=STEPS, cpus=sorted(os.sched_getaffinity(0)))
    try:
        run(command, env)
    finally:
        for path in (Path("long.log"), Path("resident.err")):
            if path.exists():
                print(path.read_text()[-1300:])


if __name__ == "__main__":
    main()
