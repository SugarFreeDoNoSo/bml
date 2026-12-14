"""Validate the raw resident L1 panel and recompute the matched decode results."""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

if __package__:
    from .l1_bench import CONTROL, available, schedule
    from .suite_report import summarize_suite
    from .validate import numbers, records, require, single
else:
    from l1_bench import CONTROL, available, schedule
    from suite_report import summarize_suite
    from validate import numbers, records, require, single

BASE = "0-base-0"


def check_tiles(log, kib, mode, pair, n):
    require(single(log, "KERNEL") == dict(select="portable", share_input=str(int(mode != "base"))),
            "selector or conversion policy")
    if not kib:
        require(not records(log, "TILES"), "unexpected tiling")
        return 0
    stats = single(log, "TILES")
    require(int(stats["bytes"]) == kib*1024 and stats["dot"] == mode and
            int(stats["pairing"]) == pair and int(stats["evaluations"]) == n, "tile provenance")
    pairs = int(stats["pairs"])
    require(0 <= 2*pairs <= n*pair, "pair count")
    # This particular, digest-pinned bank is all Q4_K, including Down.
    simd = 0 if mode == "ggml" else n*3072
    require(int(stats["simd_rows"]) == simd and int(stats["ggml_rows"]) == n*3072-simd,
            "product coverage")
    return pairs


def read_trial(parent, item, i, job):
    require((item["i"], item["job"]) == (i, job), "missing or reordered job")
    status = single(item["status"], "REPLICAS")
    require(status["group"] == str(i) and status["n"] == status["ok"] == "1" and
            0 < float(status["seconds"]) < math.inf, "failed replica")
    _, kib, mode, pair, lanes, steps = job.split("-")
    width, length = int(lanes), int(steps)
    log = item["log"]
    require(log.endswith("COMPLETE\n") and log.splitlines().count("COMPLETE") == 1 and
            not records(log, "COVER"), "unfinished or selective job")
    result, = summarize_suite(parent.removesuffix("COMPLETE\n")+log)
    require(single(log, "BEGIN") == dict(id="0", first="1", lanes=lanes, steps=steps,
            chunk="8", reuse="1", threads="4", grouped="1", fixed="1"), "case mismatch")
    info = single(log, "MEASURE")
    require(float(status["seconds"]) >= result["decode_s"]+result["prefill_s"], "child duration")
    n = (int(info["prompt"])+width*length)*320
    pairs = check_tiles(log, int(kib), mode, int(pair), n)
    outputs = [(int(x["input"]), int(x["masked"]), numbers(x["ids"])) for x in records(log, "LANE")]
    return dict(variant=f"{kib}-{mode}-{pair}", lanes=width, steps=length, outputs=outputs,
                pairs=pairs, evaluations=n, tps=result["aggregate_tps"], decode_s=result["decode_s"],
                prefill=result["prefill_s"], elapsed_p95_ms=result["p95_step_ms"],
                major=result["major_faults"])


def compare(rows):
    references = {}
    for row in rows:
        key = (row["lanes"], row["steps"])
        if row["variant"] == BASE:
            references.setdefault(key, row["outputs"])
    for row in rows:
        key = (row["lanes"], row["steps"])
        require(row["outputs"] == references[key],
                f"ID, prompt or mask mismatch for {row['variant']} at {key}")
    return references


def confirm(rows):
    groups = {}
    for row in rows:
        if row["steps"] == 64:
            groups.setdefault(row["variant"], []).append(row)
    result = {}
    for variant, series in groups.items():
        require(len(series) == 3 and all(x["lanes"] == 2 for x in series), "confirmation count")
        rates = [x["tps"] for x in series]
        pooled = 384/sum(x["decode_s"] for x in series)
        result[variant] = dict(tps=rates, median_tps=median(rates), pooled_tps=pooled,
                               median_p95_ms=median(x["elapsed_p95_ms"] for x in series),
                               median_prefill_s=median(x["prefill"] for x in series),
                               paired_fraction=2*sum(x["pairs"] for x in series) /
                               sum(x["evaluations"] for x in series),
                               major_faults=sum(x["major"] for x in series))
    baseline = result[BASE]
    for stats in result.values():
        gain = stats["median_tps"]/baseline["median_tps"]-1
        latency = stats["median_p95_ms"]/baseline["median_p95_ms"]-1
        stats.update(gain_pct=100*gain, p95_change_pct=100*latency,
                     passes_screen=gain >= .05 and latency <= .05)
    return result


def incremental_pairs(rows):
    """Estimate the reuse opportunity in rounds 9..64, excluding the common prefill."""
    short = [r for r in rows if r["lanes"] == 2 and r["steps"] == 8 and r["variant"].endswith("-1")]
    long = [r for r in rows if r["lanes"] == 2 and r["steps"] == 64 and r["variant"].endswith("-1")]
    require(len({r["pairs"] for r in short}) == len({r["pairs"] for r in long}) == 1,
            "inconsistent expert overlap")
    a, b = short[0], long[0]
    for (_, _, head), (_, _, seq) in zip(a["outputs"], b["outputs"]):
        require(seq[:len(head)] == head, "different decode prefix")
    pairs = b["pairs"]-a["pairs"]
    evaluations = b["evaluations"]-a["evaluations"]
    require(evaluations == 56*2*320 and 0 <= 2*pairs <= evaluations, "incremental pair count")
    return dict(rounds=56, evaluations=evaluations, pairs=pairs,
                paired_evaluations_pct=200*pairs/evaluations,
                potentially_repeated_weights_pct=100*pairs/evaluations)


def report(meta, trials):
    pin = json.loads(CONTROL.read_text())["invariants"]
    for item, key in (("bank", "expert_bank"), ("core", "tokenizer_container_sha256"),
                      ("dag", "dag_sha256")):
        require(meta[item] == pin[key], "digest mismatch")
    parent = meta["parent"]
    require(parent.endswith("COMPLETE\n") and single(parent, "DAG") ==
            dict(stage="3", ops="243", cut="20", protocol="2") and
            single(parent, "BANK") == dict(manifest=meta["bank"], partitions="4",
                                           bundles="68", records="30720", rpc="0") and
            int(single(parent, "RESIDENT")["bytes"]) == 18119393280, "resident bank")
    jobs = list(schedule(available(meta["native"])))
    require(len(jobs) == len(trials), "incomplete panel")
    rows = [read_trial(parent, item, i, jobs[i]) for i, item in enumerate(trials)]
    references = compare(rows)
    old = CONTROL.with_name("timed-4.txt").read_text()
    previous = [numbers(x["ids"]) for x in records(old, "LANE") if x["id"] == "1"]
    current = [ids for _, _, ids in references[(2, 64)]]
    return dict(trials=len(rows), decode_tokens=sum(x["steps"]*x["lanes"] for x in rows),
                checked_ids=sum((x["steps"]+1)*x["lanes"] for x in rows),
                same_ids_as_historical_control=current == previous, confirmation=confirm(rows),
                incremental_overlap=incremental_pairs(rows),
                screen=[dict(lanes=x["lanes"], variant=x["variant"], tps=x["tps"])
                        for x in rows if x["steps"] == 8])


def parse_panel(lines):
    """Extract the same observations from the shell log or exported task messages."""
    paths = {"model/experts/manifest.json": "bank", "model/graph.dag": "dag",
             "model/core.bmlx": "core", "bmlx-stage": "binary", "bmlx-dag": "generator"}
    native, trials, meta = [], [], {}
    for line in lines:
        digest = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        if digest and digest[2] in paths:
            key = paths[digest[2]]
            require(key not in meta, "duplicate digest")
            meta[key] = digest[1]
        elif line.startswith("L1_TEST "):
            native.append(line)
        elif line.startswith("PARENT "):
            require("parent" not in meta, "duplicate parent")
            meta["parent"] = json.loads(line[7:])
        elif line.startswith("TRIAL "):
            trials.append(json.loads(line[6:]))
    require(set(paths.values()) <= meta.keys() and "parent" in meta, "missing build records")
    return dict(meta, native="\n".join(native)), trials


def load_report(root):
    if root.is_file():
        return report(*parse_panel(root.read_text().splitlines()))
    meta = json.loads((root/"meta.json").read_text())
    trials = [json.loads(x) for x in (root/"trials.jsonl").read_text().splitlines()]
    return report(meta, trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="run_l1.sh log or evidence directory")
    print(json.dumps(load_report(parser.parse_args().source), indent=2, allow_nan=False))
