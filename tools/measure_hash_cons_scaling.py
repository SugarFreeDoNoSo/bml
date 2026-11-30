#!/usr/bin/env python3
"""Measure and validate sublinear O(n^k) (k < 1) Hash Consing evaluation scaling."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_FAMILIES: dict[str, tuple[int, ...]] = {
    "square_repeated_chain": (4, 8, 16, 32, 64, 128),
    "binary_repeated_tree": (2, 4, 6, 8, 10, 12),
}
EXPECTED_VARIANTS: tuple[str, ...] = (
    "direct_unshared",
    "rpn_unshared",
    "rpn_hash_cons",
)
EXPECTED_SAMPLES = 11

# Two-tailed 95% Student-t critical values for df = 1..30 (exact to 6 decimals).
T_CRIT_95: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    12: 2.178813,
    15: 2.131450,
    20: 2.085963,
    30: 2.042272,
}

PROVENANCE_SOURCES: tuple[str, ...] = (
    "crates/compiler/src/hash_cons.rs",
    "crates/compiler/src/rpn.rs",
    "crates/compiler/benches/support/hash_cons_family.rs",
    "crates/compiler/examples/hash_cons_scaling.rs",
    "crates/compiler/benches/hash_cons_scaling.rs",
    "crates/compiler/tests/hash_cons_scaling_contracts.rs",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "tools/measure_hash_cons_scaling.py",
)


def run(command: list[str]) -> str:
    return subprocess.check_output(command, cwd=ROOT, text=True)


def capture_hardware() -> str:
    for cmd in (
        ["lscpu"],
        ["sysctl", "-n", "machdep.cpu.brand_string"],
    ):
        try:
            out = subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
            if out:
                if cmd[0] == "lscpu":
                    return out
                return (
                    f"{out} | {platform.platform()} | "
                    f"arch={platform.machine()} | logical_cpus={os.cpu_count()}"
                )
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    return (
        f"{platform.platform()} | arch={platform.machine()} | "
        f"logical_cpus={os.cpu_count()}"
    )


def expected_logical_bml_ops(family: str, parameter: int) -> int:
    if family == "square_repeated_chain":
        return parameter * parameter + 2 * (parameter - 1)
    if family == "binary_repeated_tree":
        return 3 * ((1 << parameter) - 1)
    raise ValueError(f"Unknown family: {family}")


def expected_unique_bml_nodes(family: str, parameter: int, variant: str) -> int:
    if variant == "rpn_hash_cons":
        if family == "square_repeated_chain":
            return 1 if parameter == 1 else 2 * parameter
        if family == "binary_repeated_tree":
            return 3 * parameter
    return expected_logical_bml_ops(family, parameter)


def t_critical_95(df: int) -> float:
    if df in T_CRIT_95:
        return T_CRIT_95[df]
    if df > 30:
        return 1.959964
    raise ValueError(f"Unsupported degrees of freedom for 95% CI: {df}")


def fit_power_law(points: list[tuple[float, float]]) -> dict[str, Any]:
    """Fit y = c * n^k via OLS on (ln(n), ln(y)) with 95% CI on k."""
    m = len(points)
    if m < 3:
        raise ValueError(f"Power-law fit with CI requires at least 3 points, got {m}")
    xs = []
    ys = []
    for n, y in points:
        if n <= 0 or y <= 0 or not math.isfinite(n) or not math.isfinite(y):
            raise ValueError(f"Non-positive or non-finite point in power-law fit: ({n}, {y})")
        xs.append(math.log(n))
        ys.append(math.log(y))

    mean_x = sum(xs) / m
    mean_y = sum(ys) / m
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 0.0:
        raise ValueError("Degenerate x values in power-law fit")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    syy = sum((y - mean_y) ** 2 for y in ys)

    k = sxy / sxx
    intercept = mean_y - k * mean_x
    residuals = [y - (intercept + k * x) for x, y in zip(xs, ys)]
    sse = sum(r * r for r in residuals)
    r_squared = 1.0 if syy == 0.0 else max(0.0, 1.0 - sse / syy)
    df = m - 2
    se_k = math.sqrt(sse / (df * sxx))
    t_val = t_critical_95(df)
    ci95_low = k - t_val * se_k
    ci95_high = k + t_val * se_k

    return {
        "points": m,
        "n_min": min(n for n, _ in points),
        "n_max": max(n for n, _ in points),
        "exponent_k": k,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "std_err_k": se_k,
        "intercept_ln_c": intercept,
        "prefactor_c": math.exp(intercept),
        "r_squared": r_squared,
    }


def quantile_iqr(samples: list[float]) -> float:
    ordered = sorted(samples)
    q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return q3 - q1


def validate_and_summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected_keys = {
        (family, param, variant)
        for family, params in EXPECTED_FAMILIES.items()
        for param in params
        for variant in EXPECTED_VARIANTS
    }
    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["family"], int(row["parameter"]), row["variant"])
        if key in indexed:
            raise ValueError(f"Duplicate measurement case: {key}")
        indexed[key] = row

    if set(indexed.keys()) != expected_keys:
        missing = sorted(expected_keys - set(indexed.keys()))
        extra = sorted(set(indexed.keys()) - expected_keys)
        raise ValueError(f"Case set mismatch: missing={missing}, extra={extra}")

    enriched_cases: list[dict[str, Any]] = []
    for family, params in EXPECTED_FAMILIES.items():
        for param in params:
            expected_n = expected_logical_bml_ops(family, param)
            group = {v: indexed[(family, param, v)] for v in EXPECTED_VARIANTS}

            ref_x1 = group["direct_unshared"]["oracle_x1_bits"]
            ref_x2 = group["direct_unshared"]["oracle_x2_bits"]
            if ref_x1 == ref_x2:
                raise ValueError(f"Non-dynamic constant oracle for {family}({param})")

            medians: dict[str, float] = {}
            for variant in EXPECTED_VARIANTS:
                row = group[variant]
                if int(row["logical_bml_ops"]) != expected_n:
                    raise ValueError(
                        f"Unexpected logical_bml_ops for {(family, param, variant)}: "
                        f"{row['logical_bml_ops']} != {expected_n}"
                    )
                exp_unique = expected_unique_bml_nodes(family, param, variant)
                if int(row["unique_bml_nodes"]) != exp_unique:
                    raise ValueError(
                        f"Unexpected unique_bml_nodes for {(family, param, variant)}: "
                        f"{row['unique_bml_nodes']} != {exp_unique}"
                    )
                if int(row["const_pool_len"]) != 0:
                    raise ValueError(
                        f"Constant folding detected (const_pool_len={row['const_pool_len']}) "
                        f"for {(family, param, variant)}"
                    )
                if row["oracle_x1_bits"] != ref_x1 or row["oracle_x2_bits"] != ref_x2:
                    raise ValueError(f"Oracle mismatch across variants for {(family, param, variant)}")
                samples = [float(s) for s in row["sample_ns_per_eval"]]
                if len(samples) != EXPECTED_SAMPLES:
                    raise ValueError(
                        f"Expected {EXPECTED_SAMPLES} samples for {(family, param, variant)}, "
                        f"got {len(samples)}"
                    )
                if any(s <= 0.0 or not math.isfinite(s) for s in samples):
                    raise ValueError(f"Invalid sample latency for {(family, param, variant)}")
                if int(row["evals_per_sample"]) < 1:
                    raise ValueError(f"Invalid evals_per_sample for {(family, param, variant)}")
                medians[variant] = statistics.median(samples)

            for variant in EXPECTED_VARIANTS:
                row = group[variant]
                samples = [float(s) for s in row["sample_ns_per_eval"]]
                med = medians[variant]
                enriched_cases.append(
                    {
                        **row,
                        "median_ns_per_eval": med,
                        "mean_ns_per_eval": statistics.fmean(samples),
                        "min_ns_per_eval": min(samples),
                        "max_ns_per_eval": max(samples),
                        "iqr_ns_per_eval": quantile_iqr(samples),
                        "dag_compression_ratio": float(expected_n) / float(row["unique_bml_nodes"]),
                        "speedup_vs_rpn_unshared": medians["rpn_unshared"] / med,
                        "speedup_vs_direct_unshared": medians["direct_unshared"] / med,
                    }
                )

    fits: dict[str, dict[str, Any]] = {}
    for family in EXPECTED_FAMILIES:
        fits[family] = {}
        for variant in EXPECTED_VARIANTS:
            family_rows = [
                c
                for c in enriched_cases
                if c["family"] == family and c["variant"] == variant
            ]
            family_rows.sort(key=lambda c: int(c["logical_bml_ops"]))
            all_time = [(float(c["logical_bml_ops"]), float(c["median_ns_per_eval"])) for c in family_rows]
            asymp_time = [(n, t) for n, t in all_time if n >= 100.0]
            all_nodes = [(float(c["logical_bml_ops"]), float(c["unique_bml_nodes"])) for c in family_rows]
            entry: dict[str, Any] = {
                "runtime_all_points": fit_power_law(all_time),
                "runtime_asymptotic_n_ge_100": fit_power_law(asymp_time),
                "unique_bml_nodes_all_points": fit_power_law(all_nodes),
            }
            if variant != "direct_unshared":
                all_rpn = [(float(c["logical_bml_ops"]), float(c["rpn_ops"])) for c in family_rows]
                entry["rpn_ops_all_points"] = fit_power_law(all_rpn)
            fits[family][variant] = entry

    # Strict acceptance gates matching OpenSpec 2.8 criteria:
    # - rpn_hash_cons must demonstrate sublinear O(n^k) with k < 1 (and 95% CI upper bound well below 1).
    # - unshared controls must remain near-linear (k > 0.85 asymptotically), proving comparable work.
    checks: list[dict[str, Any]] = []
    gates = [
        ("square_repeated_chain", "rpn_hash_cons", "runtime_all_points", "ci95_high", "<", 0.85),
        ("square_repeated_chain", "rpn_hash_cons", "runtime_asymptotic_n_ge_100", "ci95_high", "<", 0.85),
        ("square_repeated_chain", "rpn_unshared", "runtime_asymptotic_n_ge_100", "exponent_k", ">", 0.85),
        ("square_repeated_chain", "direct_unshared", "runtime_asymptotic_n_ge_100", "exponent_k", ">", 0.85),
        ("binary_repeated_tree", "rpn_hash_cons", "runtime_all_points", "ci95_high", "<", 0.50),
        ("binary_repeated_tree", "rpn_hash_cons", "runtime_asymptotic_n_ge_100", "ci95_high", "<", 0.50),
        ("binary_repeated_tree", "rpn_unshared", "runtime_asymptotic_n_ge_100", "exponent_k", ">", 0.85),
        ("binary_repeated_tree", "direct_unshared", "runtime_asymptotic_n_ge_100", "exponent_k", ">", 0.85),
    ]
    failures: list[str] = []
    for family, variant, fit_name, metric, op, threshold in gates:
        val = float(fits[family][variant][fit_name][metric])
        passed = (val < threshold) if op == "<" else (val > threshold)
        checks.append(
            {
                "family": family,
                "variant": variant,
                "fit": fit_name,
                "metric": metric,
                "operator": op,
                "threshold": threshold,
                "observed": val,
                "passed": passed,
            }
        )
        if not passed:
            failures.append(
                f"{family}/{variant}/{fit_name}.{metric}={val:.4f} failed {op} {threshold}"
            )

    if failures:
        raise ValueError("Sublinear scaling acceptance check failed: " + "; ".join(failures))

    return {
        "fits": fits,
        "acceptance_checks": checks,
        "cases": enriched_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional pre-captured JSON output from hash_cons_scaling example.",
    )
    args = parser.parse_args()

    command = [
        "cargo",
        "run",
        "-p",
        "bml-compiler",
        "--example",
        "hash_cons_scaling",
        "--release",
        "--locked",
    ]
    if args.input is not None:
        raw_rows = json.loads(args.input.read_text())
    else:
        raw_rows = json.loads(run(command))

    summary = validate_and_summarize(raw_rows)
    report = {
        "schema": 1,
        "measured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "command": command,
        "revision": run(["git", "rev-parse", "HEAD"]).strip(),
        "worktree_dirty": bool(run(["git", "status", "--porcelain"])),
        "compiler": run(["rustc", "-vV"]).strip(),
        "flags": {
            name: os.environ.get(name)
            for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")
        },
        "hardware": capture_hardware(),
        "source_sha256": {
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in PROVENANCE_SOURCES
        },
        "definition_of_n": (
            "n = logical_bml_ops: exact count of BML operator applications in the "
            "unshared expression tree (square_repeated_chain(s): n = s^2 + 2*(s - 1); "
            "binary_repeated_tree(d): n = 3*(2^d - 1))."
        ),
        "scope": (
            "Single-thread evaluation latency of compiled dynamic pure-BML expressions "
            "(runtime Var(0), zero constant folding: const_pool_len == 0 verified on all "
            "cases, exact bit-level oracle parity on x in {1.0, 2.0}). "
            "Sublinear O(n^k) (k < 1) holds for repeated evaluation after one-time DAG "
            "construction/linearization; construction time (build_ns) is reported separately "
            "and scales linearly with the unshared constructor traversal O(n). "
            "Does not claim hardware PMU cache residency or LLM inference tokens/s speedups."
        ),
        **summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    for family in EXPECTED_FAMILIES:
        hc_all = summary["fits"][family]["rpn_hash_cons"]["runtime_all_points"]
        hc_asymp = summary["fits"][family]["rpn_hash_cons"]["runtime_asymptotic_n_ge_100"]
        un_asymp = summary["fits"][family]["rpn_unshared"]["runtime_asymptotic_n_ge_100"]
        print(
            f"{family}: rpn_hash_cons k(all)={hc_all['exponent_k']:.4f} "
            f"[{hc_all['ci95_low']:.4f}, {hc_all['ci95_high']:.4f}] R2={hc_all['r_squared']:.4f} | "
            f"k(n>=100)={hc_asymp['exponent_k']:.4f} "
            f"[{hc_asymp['ci95_low']:.4f}, {hc_asymp['ci95_high']:.4f}] | "
            f"rpn_unshared k(n>=100)={un_asymp['exponent_k']:.4f}"
        )
    print(f"Recorded {len(summary['cases'])} cases in {args.output}")


if __name__ == "__main__":
    main()
