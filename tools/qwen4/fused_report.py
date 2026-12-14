"""Recompute AVX2 expert microbenchmarks or full Qwen4 resident runs."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .l1_bench import CONTROL, fusion_schedule
    from .l1_report import parse_panel
    from .suite_report import summarize_suite
    from .validate import numbers, records, require, single
else:
    from l1_bench import CONTROL, fusion_schedule
    from l1_report import parse_panel
    from suite_report import summarize_suite
    from validate import numbers, records, require, single


def counters(log):
    events = records(log, "PMU")
    require([e["event"] for e in events] in (["retired_l1", "retired_l2", "retired_l3"],
                                             ["read_l1d", "read_l2", "read_llc"]), "cache event set")
    for item in events:
        if item["available"] == "0":
            require(int(item["error"]) > 0 and "raw" not in item, "ambiguous missing counter")
        else:
            require(item["available"] == "1" and int(item["raw"]) >= 0 and
                    0 < int(item["running"]) <= int(item["enabled"]), "invalid counter")
    return events


def native(log):
    require([r["mixed"] for r in records(log, "FUSED_TEST")
             if r.get("equal") == "1" and r["sizes"] == "8"] == ["0", "1"], "native parity")
    require(single(log, "FUSED_DISPATCH") == dict(threads="4", rows="11", equal="1"), "scatter")


def micro(log):
    native(log)
    timings = records(log, "BENCH")
    expected = [(n, rep, mode) for n in (2, 4, 8) for rep in range(8)
                for mode in (rep % 2, 1-rep % 2)]
    require(len(timings) == len(expected), "missing samples")
    checksums, rates = {}, {}
    for row, (n, rep, serial) in zip(timings, expected):
        require([int(row[k]) for k in ("group", "rep", "serial", "evals")] ==
                [n, rep, serial, n*128], "trial order or volume")
        checksum = float.fromhex(row["checksum"])
        require(math.isfinite(checksum) and checksums.setdefault(n, checksum) == checksum,
                "microbenchmark drift")
        seconds = float(row["seconds"])
        require(0 < seconds < math.inf, "time")
        if rep:
            rates.setdefault((n, serial), []).append(128*n/seconds)
    groups = {}
    for n in (2, 4, 8):
        base, fused = [median(rates[n, mode]) for mode in (1, 0)]
        groups[str(n)] = dict(ggml_evals_s=base, avx2_evals_s=fused,
                              improvement_pct=100*(fused/base-1))
    return dict(unit="expert evaluations per second", groups=groups, pmu=counters(log))


def coverage(log, mode, lanes, steps):
    phases = records(log, "FUSION")
    if mode == "base":
        require(not phases, "treatment in control")
        return {}
    require([item["phase"] for item in phases] == ["prefill", "decode"], "phase order")
    timing = single(log, "MEASURE")
    result = {}
    for phase, n in zip(phases, (int(timing["prompt"]), lanes*steps)):
        groups, work = numbers(phase["groups"]), numbers(phase["work"])
        evaluations = n*320
        require(int(phase["cap"]) == lanes and phase["serial"] == str(int(mode == "serial")),
                "fusion mode")
        require(len(groups) == 8 and min(groups) >= 0 and not any(groups[lanes:]) and
                sum(i*x for i, x in enumerate(groups, 1)) == evaluations and
                int(phase["evaluations"]) == evaluations, "group histogram")
        require(len(work) == 4 and min(work) > 0 and sum(work) == evaluations, "thread coverage")
        # The pinned Qwen4 bank is entirely Q4_K. Only singletons fall back.
        passes = evaluations if mode == "serial" else sum(groups)
        shared = 0 if mode == "serial" else evaluations-groups[0]
        require(int(phase["passes"]) == passes and int(phase["fused"]) == shared,
                "weight passes")
        result[phase["phase"]] = dict(groups=groups, work=work, fused=shared, passes=passes,
                                      evaluations=evaluations)
    require([a+b for a,b in zip(result["prefill"]["work"],result["decode"]["work"])] ==
            numbers(timing["calls"]), "per-thread accounting")
    return result


def full(log):
    native(log)
    meta, items = parse_panel(log.splitlines())
    pin = json.loads(CONTROL.read_text())["invariants"]
    for key, name in (("bank", "expert_bank"), ("dag", "dag_sha256"),
                      ("core", "tokenizer_container_sha256")):
        require(meta[key] == pin[name], "artifact digest")
    parent = meta["parent"]
    require(parent.endswith("COMPLETE\n") and single(parent, "DAG") ==
            dict(stage="3", ops="243", cut="20", protocol="2") and
            single(parent, "BANK") == dict(manifest=meta["bank"], partitions="4",
                                          bundles="68", records="30720", rpc="0") and
            single(parent, "RESIDENT")["bytes"] == "18119393280", "resident inventory")
    panel = list(fusion_schedule())
    require(len(panel) == len(items), "incomplete panel")
    ids, paths, samples = {}, {}, {}
    checked = 0
    pmu = []
    for i, (item, job) in enumerate(zip(items, panel)):
        require(item["i"] == i and item["job"] == job, "job order")
        status = single(item["status"], "REPLICAS")
        require(status["group"] == str(i) and status["n"] == status["ok"] == "1", "failed child")
        _, cap, mode, width, length = job.split("-")
        lanes, steps = int(width), int(length)
        trace = item["log"]
        require(trace.endswith("COMPLETE\n") and trace.splitlines().count("COMPLETE") == 1 and
                not records(trace, "COVER") and not records(trace, "TILES"), "incomplete trial")
        require(single(trace, "KERNEL") == dict(select="portable", share_input=str(int(cap != "0"))),
                "wrong kernel")
        require(single(trace, "BEGIN") == dict(id="0", first="1", lanes=width, steps=length,
                chunk="8", reuse="1", threads="4", grouped="1", fixed="1"), "case mismatch")
        result, = summarize_suite(parent.removesuffix("COMPLETE\n")+trace, fusion_panel=True)
        require(result["decode_s"]+result["prefill_s"] <= float(status["seconds"]) < math.inf,
                "wall time")
        outputs = [(r["input"], r["masked"], numbers(r["ids"])) for r in records(trace, "LANE")]
        require(ids.setdefault((lanes, steps), outputs) == outputs, "ID or mask drift")
        checked += lanes*(steps+1)
        pmu.append(counters(trace))
        phases = coverage(trace, mode, lanes, steps)
        if mode != "base":
            assignment = [(p["groups"], p["work"]) for p in phases.values()]
            require(paths.setdefault(lanes, assignment) == assignment, "different assignment")
        if steps != 8:
            samples.setdefault((lanes, mode), []).append(result)
    data = {}
    for lanes in (2, 4, 8):
        stats = {}
        for mode in ("base", "serial", "avx2"):
            rows = samples[lanes, mode]
            require(len(rows) == 3, "replication")
            rates = [r["aggregate_tps"] for r in rows]
            stats[mode] = dict(tps=rates, median_tps=median(rates),
                               p95_ms=median(r["p95_step_ms"] for r in rows),
                               prefill_s=median(r["prefill_s"] for r in rows))
        candidate = stats["avx2"]
        gain = candidate["median_tps"]/stats["base"]["median_tps"]-1
        latency = candidate["p95_ms"]/stats["base"]["p95_ms"]-1
        groups, work = paths[lanes][1]
        data[str(lanes)] = dict(variants=stats, gain_pct=gain*100, p95_change_pct=latency*100,
                                passes_screen=gain >= .05 and latency <= .05,
                                groups=groups, work=work, saved_passes=128*320-sum(groups))
    return dict(comparison=data, checked_ids=checked, trials=len(items), trial_pmu=pmu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--micro", action="store_true")
    args = parser.parse_args()
    print(json.dumps((micro if args.micro else full)(args.log.read_text()), indent=2, allow_nan=False))
