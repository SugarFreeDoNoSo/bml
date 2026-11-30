#!/usr/bin/env python3
"""Measure native F32 packing/allocation/RSS and opt-in FMA experiments."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import audit_f32_isa_binary as isa_audit

EXACT_AVX_TARGETS = (
    "bml_kernels::native_f32::project_avx_rows",
    "bml_kernels::native_f32::PackedHead::vector",
)
EXPERIMENTAL_FMA_TARGETS = (
    "bml_kernels::native_f32_fma_experimental::project_avx_fma_rows",
    "bml_kernels::native_f32_fma_experimental::vector_packed_avx_fma",
)
FMA_PACKED_PD_RE = re.compile(r"^vfmadd(?:132|213|231)pd$")
EXPECTED_POLICY = "experimental-f32-widened-to-f64-ordered-fma-f32-output"
EXPECTED_WORKLOADS = (
    "small_259x64",
    "medium_4096x288",
    "stories15m_head_32000x288",
)
CROSSOVER_EVAL_COUNTS = (1, 2, 4, 8, 16, 32, 64)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_capture(args, env=None):
    return subprocess.check_output(args, cwd=ROOT, text=True, env=env)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median_and_iqr(values):
    ordered = sorted(values)
    med = statistics.median(ordered)
    mid = len(ordered) // 2
    lower = ordered[:mid]
    upper = ordered[mid + (len(ordered) % 2):]
    iqr = statistics.median(upper) - statistics.median(lower) if lower and upper else 0.0
    return float(med), float(iqr)


def audit_fma_symbol(disassembly, symbols, target):
    name, start, size = isa_audit.resolve_symbol(symbols, target)
    require(size > 0, f"Zero-sized experimental FMA symbol: {name}")
    instructions = isa_audit.parse_function_instructions(disassembly, name, start, size)
    counts = {}
    fma_packed_hits = []
    fma_any_hits = []
    avx2_hits = []
    avx_vector_ops = []
    for address, mnemonic, operands in instructions:
        counts[mnemonic] = counts.get(mnemonic, 0) + 1
        if FMA_PACKED_PD_RE.match(mnemonic):
            fma_packed_hits.append(
                {"address": hex(address), "mnemonic": mnemonic, "operands": operands}
            )
        if isa_audit.FMA_RE.match(mnemonic):
            fma_any_hits.append(
                {"address": hex(address), "mnemonic": mnemonic, "operands": operands}
            )
        if isa_audit.AVX2_ONLY_RE.match(mnemonic):
            avx2_hits.append(
                {"address": hex(address), "mnemonic": mnemonic, "operands": operands}
            )
        if mnemonic.startswith("v"):
            avx_vector_ops.append(mnemonic)
    require(
        bool(fma_packed_hits),
        f"Experimental FMA symbol {name} missing required packed vfmadd*pd instruction",
    )
    require(
        not avx2_hits,
        f"Unexpected AVX2-only instruction(s) in experimental FMA symbol {name}: {avx2_hits}",
    )
    return {
        "target": target,
        "symbol": name,
        "address": hex(start),
        "bytes": size,
        "instruction_count": len(instructions),
        "fma_packed_pd_instructions": fma_packed_hits,
        "fma_all_instructions": fma_any_hits,
        "avx_mnemonics": sorted(set(avx_vector_ops)),
        "avx2_only_instructions": avx2_hits,
        "mnemonic_counts": dict(sorted(counts.items())),
    }


def audit_experimental_binary(binary_bytes, nm_output, objdump_output):
    isa_audit.validate_elf64_x86_64(binary_bytes)
    symbols = isa_audit.parse_symbols(nm_output)
    exact_audited = [
        isa_audit.audit_symbol(objdump_output, symbols, target)
        for target in EXACT_AVX_TARGETS
    ]
    fma_audited = [
        audit_fma_symbol(objdump_output, symbols, target)
        for target in EXPERIMENTAL_FMA_TARGETS
    ]
    return {
        "exact_avx_isolated": True,
        "exact_avx_fma_detected": False,
        "exact_avx_avx2_required": False,
        "experimental_fma_detected": True,
        "experimental_fma_avx2_required": False,
        "exact_avx_symbols": exact_audited,
        "experimental_fma_symbols": fma_audited,
    }


def validate_and_summarize(raw_report, child_max_rss_bytes=None):
    require(raw_report.get("allocator_positive_control_ok") is True,
            "allocator positive control failed")
    reps = raw_report.get("repetitions")
    require(reps == 7, f"expected 7 repetitions, got {reps}")
    require(raw_report.get("fma_policy") == EXPECTED_POLICY,
            f"unexpected FMA numerical policy: {raw_report.get('fma_policy')}")
    avx_avail = raw_report.get("avx_available")
    fma_avail = raw_report.get("fma_available")
    require(type(avx_avail) is bool and type(fma_avail) is bool,
            "availability flags must be booleans")

    # Validate genuine 32-bit FMA divergence control.
    ctrl = raw_report["fma_divergence_control"]
    require(ctrl["separate_bits"] == 0x0000_0000 and ctrl["fused_bits"] == 0xA880_0000,
            "unexpected 32-bit FMA divergence control bit patterns")
    ctrl_report = ctrl["report"]
    require(ctrl_report["is_bit_exact"] is False
            and ctrl_report["finite_bit_divergences"] == 1
            and ctrl_report["non_finite_bit_divergences"] == 0,
            "32-bit FMA divergence control must flag 1 finite bit divergence")

    # Validate lifecycle contracts (budget short by 1, overflow, pack/reuse/invalidation).
    lc = raw_report["lifecycle_contracts"]
    for err_key in ("budget_short_by_one", "shape_overflow"):
        entry = lc[err_key]
        require(entry["rejected"] is True, f"{err_key} must be rejected")
        # PackedHead::new returns Result<Self, String>; only the small error
        # diagnostic string (< 512 bytes) may be allocated, never the weight buffer.
        require(entry["requested_bytes"] < 512
                and entry["peak_additional_live_bytes"] < 512
                and entry["net_live_delta_bytes"] == 0,
                f"{err_key} allocated beyond small error message or leaked memory: {entry}")

    pack_lc = lc["pack_reuse_invalidation"]
    payload = pack_lc["payload_bytes"]
    require(payload > 0 and pack_lc["reserved_bytes"] == payload,
            "packed head reserved bytes must equal payload bytes")
    require(pack_lc["pack_allocation_calls"] == 1
            and pack_lc["pack_requested_bytes"] == payload
            and pack_lc["pack_peak_additional_live_bytes"] == payload
            and pack_lc["pack_net_live_delta_bytes"] == payload,
            "packing must perform one exact payload-sized allocation")
    require(pack_lc["reuse_allocation_calls"] == 0
            and pack_lc["reuse_requested_bytes"] == 0
            and pack_lc["reuse_checksums_equal"] is True,
            "packed head reuse must perform zero allocations and keep identical outputs")
    if avx_avail:
        require(pack_lc["reuse_runs"] == 4, "expected 4 reuse runs when AVX is available")
    require(pack_lc["live_delta_after_drop_bytes"] == 0,
            "dropping packed head must release all live packed bytes")

    expected_backends = ["scalar"]
    if avx_avail:
        expected_backends.extend(["avx_row_major", "avx_packed"])
    if fma_avail:
        expected_backends.extend(["avx_fma_experimental", "avx_packed_fma_experimental"])

    workloads = raw_report["workloads"]
    require([w["name"] for w in workloads] == list(EXPECTED_WORKLOADS),
            "unexpected workload list or order")

    summaries = []
    for w in workloads:
        w_payload = w["payload_bytes"]
        require(w_payload == w["rows"] * w["cols"] * 4,
                f"payload_bytes mismatch for {w['name']}")
        prep_samples = w["preparation_samples"]
        require(len(prep_samples) == reps, f"expected {reps} prep samples for {w['name']}")
        prep_ns = []
        rss_deltas = []
        hwm_values = []
        for idx, sample in enumerate(prep_samples):
            require(type(sample["ns"]) is int and sample["ns"] > 0,
                    f"non-positive prep ns for {w['name']}")
            require(sample["payload_bytes"] == w_payload
                    and sample["reserved_bytes"] == w_payload
                    and sample["copied_weight_bytes"] == w_payload,
                    f"prep byte count mismatch for {w['name']}")
            require(sample["allocation_calls"] == 1
                    and sample["requested_bytes"] == w_payload
                    and sample["peak_additional_live_bytes"] == w_payload
                    and sample["net_live_delta_bytes"] == w_payload,
                    f"prep allocation contract violated for {w['name']}")
            if idx + 1 < reps:
                require(sample["live_delta_after_drop_bytes"] == 0,
                        f"prep drop did not reclaim bytes for {w['name']}")
            prep_ns.append(sample["ns"])
            if (
                sample["vm_rss_before_bytes"] is not None
                and sample["vm_rss_while_live_bytes"] is not None
            ):
                rss_deltas.append(
                    sample["vm_rss_while_live_bytes"] - sample["vm_rss_before_bytes"]
                )
            if sample["vm_hwm_while_live_bytes"] is not None:
                hwm_values.append(sample["vm_hwm_while_live_bytes"])

        prep_med_ns, prep_iqr_ns = median_and_iqr(prep_ns)
        prep_summary = {
            "median_ns": prep_med_ns,
            "iqr_ns": prep_iqr_ns,
            "payload_bytes": w_payload,
            "reserved_bytes": w_payload,
            "copied_weight_bytes": w_payload,
            "allocation_calls_per_pack": 1,
            "requested_bytes_per_pack": w_payload,
            "vm_rss_delta_median_bytes": (
                float(statistics.median(rss_deltas)) if rss_deltas else None
            ),
            "vm_hwm_max_bytes": max(hwm_values) if hwm_values else None,
            "vm_hwm_vs_payload_ratio": (
                round(max(hwm_values) / w_payload, 4) if hwm_values else None
            ),
        }

        parity = w["parity_vs_scalar"]
        require(set(parity) == set(expected_backends),
                f"parity backend set mismatch for {w['name']}")
        for exact_name in [b for b in ("scalar", "avx_row_major", "avx_packed") if b in parity]:
            p = parity[exact_name]
            require(p["is_bit_exact"] is True
                    and p["finite_bit_divergences"] == 0
                    and p["non_finite_bit_divergences"] == 0,
                    f"exact backend {exact_name} diverged on {w['name']}: {p}")

        exec_backends = w["execution_backends"]
        require([b["backend"] for b in exec_backends] == expected_backends,
                f"execution backend list mismatch for {w['name']}")
        exec_summary = {}
        for b in exec_backends:
            bname = b["backend"]
            samples = b["samples"]
            require(len(samples) == reps, f"expected {reps} exec samples for {w['name']}/{bname}")
            per_eval = []
            checksums = set()
            for rep_idx, s in enumerate(samples):
                expected_order = "forward" if rep_idx % 2 == 0 else "reverse"
                require(s["order"] == expected_order,
                        f"non-alternating sample order for {w['name']}/{bname}")
                require(type(s["ns"]) is int and s["ns"] > 0 and s["per_eval_ns"] > 0,
                        f"non-positive execution time for {w['name']}/{bname}")
                require(s["allocation_calls"] == 0
                        and s["requested_bytes"] == 0
                        and s["peak_additional_live_bytes"] == 0,
                        f"kernel execution allocated memory on {w['name']}/{bname}")
                per_eval.append(float(s["per_eval_ns"]))
                checksums.add(s["checksum"])
            require(len(checksums) == 1 and next(iter(checksums)) != 0,
                    f"invalid or non-deterministic checksums across repetitions for {w['name']}/{bname}")
            med_eval, iqr_eval = median_and_iqr(per_eval)
            exec_summary[bname] = {
                "median_per_eval_ns": med_eval,
                "iqr_per_eval_ns": iqr_eval,
                "allocation_calls": 0,
                "requested_bytes": 0,
                "parity_vs_scalar": parity[bname],
            }

        scalar_med = exec_summary["scalar"]["median_per_eval_ns"]
        for bname, entry in exec_summary.items():
            entry["speedup_vs_scalar"] = round(scalar_med / entry["median_per_eval_ns"], 4)

        packing_crossover = None
        if "avx_row_major" in exec_summary and "avx_packed" in exec_summary:
            rm_med = exec_summary["avx_row_major"]["median_per_eval_ns"]
            pk_med = exec_summary["avx_packed"]["median_per_eval_ns"]
            savings_ns = rm_med - pk_med
            break_even = (
                math.ceil(prep_med_ns / savings_ns) if savings_ns > 0.0 else None
            )
            horizon = []
            for k in CROSSOVER_EVAL_COUNTS:
                rm_total = k * rm_med
                pk_total = prep_med_ns + k * pk_med
                horizon.append(
                    {
                        "evals": k,
                        "row_major_total_ns": round(rm_total, 2),
                        "packed_total_ns": round(pk_total, 2),
                        "net_benefit": pk_total < rm_total,
                        "total_speedup": round(rm_total / pk_total, 4),
                    }
                )
            packing_crossover = {
                "avx_row_major_median_per_eval_ns": rm_med,
                "avx_packed_median_per_eval_ns": pk_med,
                "prepared_kernel_speedup": round(rm_med / pk_med, 4),
                "per_eval_savings_ns": round(savings_ns, 2),
                "preparation_median_ns": prep_med_ns,
                "break_even_evals": break_even,
                "k1_no_net_benefit": not horizon[0]["net_benefit"],
                "by_eval_count": horizon,
            }

        fma_comparison = None
        if fma_avail:
            fma_comparison = {
                "row_major": {
                    "exact_avx_median_per_eval_ns": exec_summary["avx_row_major"]["median_per_eval_ns"],
                    "fma_median_per_eval_ns": exec_summary["avx_fma_experimental"]["median_per_eval_ns"],
                    "fma_speedup_vs_exact_avx": round(
                        exec_summary["avx_row_major"]["median_per_eval_ns"]
                        / exec_summary["avx_fma_experimental"]["median_per_eval_ns"],
                        4,
                    ),
                    "parity_vs_scalar": parity["avx_fma_experimental"],
                },
                "packed": {
                    "exact_avx_median_per_eval_ns": exec_summary["avx_packed"]["median_per_eval_ns"],
                    "fma_median_per_eval_ns": exec_summary["avx_packed_fma_experimental"]["median_per_eval_ns"],
                    "fma_speedup_vs_exact_avx": round(
                        exec_summary["avx_packed"]["median_per_eval_ns"]
                        / exec_summary["avx_packed_fma_experimental"]["median_per_eval_ns"],
                        4,
                    ),
                    "parity_vs_scalar": parity["avx_packed_fma_experimental"],
                },
            }

        summaries.append(
            {
                "name": w["name"],
                "rows": w["rows"],
                "cols": w["cols"],
                "payload_bytes": w_payload,
                "eval_iters_per_sample": w["eval_iters_per_sample"],
                "preparation": prep_summary,
                "execution": exec_summary,
                "packing_crossover": packing_crossover,
                "fma_vs_exact_avx": fma_comparison,
            }
        )

    return {
        "child_max_rss_bytes": child_max_rss_bytes,
        "avx_available": avx_avail,
        "fma_available": fma_avail,
        "fma_policy": raw_report["fma_policy"],
        "fma_divergence_control": ctrl,
        "lifecycle_contracts": lc,
        "workloads": summaries,
    }


def build_experiment_binary():
    env = os.environ.copy()
    env["RUSTFLAGS"] = ""
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        env["CARGO_ENCODED_RUSTFLAGS"] = "-Ctarget-cpu=x86-64"
    env["CARGO_PROFILE_RELEASE_STRIP"] = "none"
    messages = run_capture(
        [
            "cargo",
            "build",
            "-p",
            "bml-kernels",
            "--example",
            "native_f32_experiment",
            "--features",
            "native-f32-fma-experimental",
            "--release",
            "--locked",
            "--message-format=json",
        ],
        env=env,
    )
    paths = []
    for line in messages.splitlines():
        msg = json.loads(line)
        target = msg.get("target", {})
        if (
            msg.get("reason") == "compiler-artifact"
            and target.get("name") == "native_f32_experiment"
            and target.get("kind") == ["example"]
            and msg.get("executable")
        ):
            paths.append(Path(msg["executable"]))
    require(len(paths) == 1 and paths[0].is_absolute(),
            "expected one absolute native_f32_experiment executable path from Cargo")
    return paths[0]


def child_rss_bytes_from_rusage(ru_maxrss):
    # On macOS ru_maxrss is in bytes; on Linux it is in KiB.
    return int(ru_maxrss) if platform.system() == "Darwin" else int(ru_maxrss) * 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON evidence path",
    )
    args = parser.parse_args()

    binary = build_experiment_binary()
    binary_bytes = binary.read_bytes()

    disassembly_audit = None
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        nm_output = run_capture(["nm", "-S", "--defined-only", "--demangle", str(binary)])
        objdump_output = run_capture(
            ["objdump", "-d", "--no-show-raw-insn", "--demangle", str(binary)]
        )
        disassembly_audit = audit_experimental_binary(binary_bytes, nm_output, objdump_output)

    cmd = [str(binary)]
    benchmark_cpu = None
    allowed_cpus = None
    if platform.system() == "Linux" and hasattr(os, "sched_getaffinity"):
        allowed_cpus = sorted(os.sched_getaffinity(0))
        if allowed_cpus:
            benchmark_cpu = allowed_cpus[0]
            cmd = ["taskset", "--cpu-list", str(benchmark_cpu), str(binary)]

    raw_stdout = run_capture(cmd)
    child_rss = child_rss_bytes_from_rusage(
        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    )
    raw_report = json.loads(raw_stdout)
    summary = validate_and_summarize(raw_report, child_max_rss_bytes=child_rss)

    sources = [
        "crates/kernels/Cargo.toml",
        "crates/kernels/src/lib.rs",
        "crates/kernels/src/native_f32.rs",
        "crates/kernels/src/native_f32_fma_experimental.rs",
        "crates/kernels/examples/native_f32_experiment.rs",
        "tools/measure_native_f32_experiments.py",
        "tools/audit_f32_isa_binary.py",
    ]
    report = {
        "scope": "Separate native F32 packing/allocation/RSS and opt-in FMA experiments (OpenSpec native-f32-isa-backends/3.1 and 3.4)",
        "measured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "revision": run_capture(["git", "rev-parse", "HEAD"]).strip(),
        "rustc": run_capture(["rustc", "-Vv"]).strip(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "allowed_cpus": allowed_cpus,
        "benchmark_cpu": benchmark_cpu,
        "binary_name": binary.name,
        "binary_bytes": len(binary_bytes),
        "binary_sha256": hashlib.sha256(binary_bytes).hexdigest(),
        "disassembly_audit": disassembly_audit,
        "source_sha256": {s: sha256(ROOT / s) for s in sources},
        "summary": summary,
        "raw_measurements": raw_report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"native F32 experiments passed ({report['os']}/{report['architecture']}, "
        f"avx={summary['avx_available']}, fma={summary['fma_available']}, "
        f"disassembly_audited={disassembly_audit is not None})"
    )


if __name__ == "__main__":
    main()
