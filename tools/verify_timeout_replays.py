#!/usr/bin/env python3
"""Causal correspondence and replay verifier for OpenSpec bml-1-0-release 6.2.45.

Maps all 26 historical `Timeout` outcomes observed across the 58 sealed shards
of GitHub Actions campaign #45479617529 (revision 10d2b2f46142a3a8cad5f38eddbbe3f373dcb93f)
to current HEAD:
  - 4 manual-index CLI loop mutations (`i += 1` in `crates/worker/src/main.rs`)
    structurally eliminated by monotonic `while let Some(arg) = args.next()`.
  - 22 surviving sites across 6 files (21 unique `(file, line, col)` coordinates,
    as shards 25 and 26 hit two distinct operator mutations on `bml-layer-worker.rs:55:49`)
    replayed with unmodified `cargo-mutants 27.1.0` under the full workspace budget
    (`--workspace --cargo-arg=--locked --test-workspace true --jobs 2 --timeout 360 --build-timeout 600`).

This tool verifies the historical timeout set for 6.2.45; it does NOT replace or
authorize the full 64-shard mutation campaign required for 6.2.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from merge_mutation_shards import TOOL_VERSION, file_digest, require  # noqa: E402
import quality  # noqa: E402

HISTORICAL_RUN_ID = 45479617529
HISTORICAL_SNAPSHOT = "10d2b2f46142a3a8cad5f38eddbbe3f373dcb93f"

# Exact 26 historical Timeout intervals reconstructed from immutable GitHub Actions
# telemetry logs of campaign #45479617529 across its 58 completed shards.
HISTORICAL_TIMEOUTS = [
    {
        "id": "T01",
        "shard": 3,
        "job_id": 138749742075,
        "historical_file": "crates/api/src/main.rs",
        "historical_line": 520,
        "historical_col": 23,
        "telemetry_log": "crates__api__src__main.rs_line_520_col_23.log",
        "root_cause": "api_remote_socket_timeout",
        "disposition": "replay",
        "head_file": "crates/api/src/main.rs",
        "head_line": 516,
        "head_col": 23,
        "head_anchor": "if req.max_tokens == 0 {",
    },
    {
        "id": "T02",
        "shard": 61,
        "job_id": 138749758446,
        "historical_file": "crates/api/src/main.rs",
        "historical_line": 506,
        "historical_col": 5,
        "telemetry_log": "crates__api__src__main.rs_line_506_col_5.log",
        "root_cause": "api_remote_socket_timeout",
        "disposition": "replay",
        "head_file": "crates/api/src/main.rs",
        "head_line": 502,
        "head_col": 5,
        "head_anchor": "use bml_inference::{",
    },
    {
        "id": "T03",
        "shard": 11,
        "job_id": 138749742089,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 49,
        "historical_col": 9,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_49_col_9.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 49,
        "head_col": 9,
        "head_anchor": "|| limits.timeout.is_zero()",
    },
    {
        "id": "T04",
        "shard": 15,
        "job_id": 138749742284,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 45,
        "historical_col": 9,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_45_col_9.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 45,
        "head_col": 9,
        "head_anchor": "|| limits.context == 0",
    },
    {
        "id": "T05",
        "shard": 16,
        "job_id": 138749742329,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 44,
        "historical_col": 21,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_44_col_21.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 44,
        "head_col": 21,
        "head_anchor": "if max_sessions == 0",
    },
    {
        "id": "T06",
        "shard": 23,
        "job_id": 138749746127,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 55,
        "historical_col": 35,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_55_col_35.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 55,
        "head_col": 35,
        "head_anchor": "if layers.start >= layers.end || layers.end > model.config().block_count {",
    },
    {
        "id": "T07",
        "shard": 24,
        "job_id": 138749746036,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 55,
        "historical_col": 21,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_55_col_21.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 55,
        "head_col": 21,
        "head_anchor": "if layers.start >= layers.end || layers.end > model.config().block_count {",
    },
    {
        "id": "T08",
        "shard": 25,
        "job_id": 138749746010,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 55,
        "historical_col": 49,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_55_col_49.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 55,
        "head_col": 49,
        "head_anchor": "if layers.start >= layers.end || layers.end > model.config().block_count {",
    },
    {
        "id": "T09",
        "shard": 26,
        "job_id": 138749746248,
        "historical_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "historical_line": 55,
        "historical_col": 49,
        "telemetry_log": "crates__inference__src__bin__bml-layer-worker.rs_line_55_col_49.log",
        "root_cause": "layer_worker_subprocess_timeout",
        "disposition": "replay",
        "head_file": "crates/inference/src/bin/bml-layer-worker.rs",
        "head_line": 55,
        "head_col": 49,
        "head_anchor": "if layers.start >= layers.end || layers.end > model.config().block_count {",
    },
    {
        "id": "T10",
        "shard": 4,
        "job_id": 138749742198,
        "historical_file": "crates/inference/src/model.rs",
        "historical_line": 513,
        "historical_col": 53,
        "telemetry_log": "crates__inference__src__model.rs_line_513_col_53.log",
        "root_cause": "model_contracts_accept_within",
        "disposition": "replay",
        "head_file": "crates/inference/src/model.rs",
        "head_line": 630,
        "head_col": 53,
        "head_anchor": "if layers.start >= layers.end || layers.end > self.config.block_count {",
    },
    {
        "id": "T11",
        "shard": 41,
        "job_id": 138749752011,
        "historical_file": "crates/inference/src/remote.rs",
        "historical_line": 288,
        "historical_col": 60,
        "telemetry_log": "crates__inference__src__remote.rs_line_288_col_60.log",
        "root_cause": "model_contracts_accept_within",
        "disposition": "replay",
        "head_file": "crates/inference/src/remote.rs",
        "head_line": 288,
        "head_col": 60,
        "head_anchor": "if addresses.is_empty() || context == 0 || context > model.config().context_length {",
    },
    {
        "id": "T12",
        "shard": 45,
        "job_id": 138749752190,
        "historical_file": "crates/inference/src/remote.rs",
        "historical_line": 295,
        "historical_col": 36,
        "telemetry_log": "crates__inference__src__remote.rs_line_295_col_36.log",
        "root_cause": "model_contracts_accept_within",
        "disposition": "replay",
        "head_file": "crates/inference/src/remote.rs",
        "head_line": 295,
        "head_col": 36,
        "head_anchor": "if client.layers.start != next",
    },
    {
        "id": "T13",
        "shard": 47,
        "job_id": 138749753234,
        "historical_file": "crates/inference/src/remote.rs",
        "historical_line": 296,
        "historical_col": 38,
        "telemetry_log": "crates__inference__src__remote.rs_line_296_col_38.log",
        "root_cause": "model_contracts_accept_within",
        "disposition": "replay",
        "head_file": "crates/inference/src/remote.rs",
        "head_line": 296,
        "head_col": 38,
        "head_anchor": "|| client.layers.end > model.config().block_count",
    },
    {
        "id": "T14",
        "shard": 49,
        "job_id": 138749755396,
        "historical_file": "crates/inference/src/remote.rs",
        "historical_line": 297,
        "historical_col": 33,
        "telemetry_log": "crates__inference__src__remote.rs_line_297_col_33.log",
        "root_cause": "model_contracts_accept_within",
        "disposition": "replay",
        "head_file": "crates/inference/src/remote.rs",
        "head_line": 297,
        "head_col": 33,
        "head_anchor": "|| client.width != model.config().embedding_length",
    },
    {
        "id": "T15",
        "shard": 51,
        "job_id": 138749755506,
        "historical_file": "crates/runtime/src/net.rs",
        "historical_line": 97,
        "historical_col": 5,
        "telemetry_log": "crates__runtime__src__net.rs_line_97_col_5.log",
        "root_cause": "runtime_net_socket_timeout",
        "disposition": "replay",
        "head_file": "crates/runtime/src/net.rs",
        "head_line": 97,
        "head_col": 5,
        "head_anchor": "u32::try_from(msg.payload.len())",
    },
    {
        "id": "T16",
        "shard": 38,
        "job_id": 138749751874,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 167,
        "historical_col": 19,
        "telemetry_log": "crates__worker__src__main.rs_line_167_col_19.log",
        "root_cause": "worker_monotonic_cli_parser",
        "disposition": "structurally_eliminated",
        "elimination_reason": "Manual `i += 1` inside `while i < args.len()` replaced by monotonic `while let Some(arg) = args.next()` in cce9347.",
    },
    {
        "id": "T17",
        "shard": 41,
        "job_id": 138749752011,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 180,
        "historical_col": 19,
        "telemetry_log": "crates__worker__src__main.rs_line_180_col_19.log",
        "root_cause": "worker_monotonic_cli_parser",
        "disposition": "structurally_eliminated",
        "elimination_reason": "Manual `i += 1` inside `while i < args.len()` replaced by monotonic `while let Some(arg) = args.next()` in cce9347.",
    },
    {
        "id": "T18",
        "shard": 44,
        "job_id": 138749752800,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 199,
        "historical_col": 19,
        "telemetry_log": "crates__worker__src__main.rs_line_199_col_19.log",
        "root_cause": "worker_monotonic_cli_parser",
        "disposition": "structurally_eliminated",
        "elimination_reason": "Manual `i += 1` inside `while i < args.len()` replaced by monotonic `while let Some(arg) = args.next()` in cce9347.",
    },
    {
        "id": "T19",
        "shard": 49,
        "job_id": 138749755396,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 223,
        "historical_col": 19,
        "telemetry_log": "crates__worker__src__main.rs_line_223_col_19.log",
        "root_cause": "worker_monotonic_cli_parser",
        "disposition": "structurally_eliminated",
        "elimination_reason": "Manual `i += 1` inside `while i < args.len()` replaced by monotonic `while let Some(arg) = args.next()` in cce9347.",
    },
    {
        "id": "T20",
        "shard": 51,
        "job_id": 138749755506,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 232,
        "historical_col": 21,
        "telemetry_log": "crates__worker__src__main.rs_line_232_col_21.log",
        "root_cause": "worker_subprocess_startup_wait",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 220,
        "head_col": 21,
        "head_anchor": '"--layer-start" => {',
    },
    {
        "id": "T21",
        "shard": 54,
        "job_id": 138749755777,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 250,
        "historical_col": 21,
        "telemetry_log": "crates__worker__src__main.rs_line_250_col_21.log",
        "root_cause": "worker_subprocess_startup_wait",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 238,
        "head_col": 21,
        "head_anchor": '"--symbolic-max-steps" => {',
    },
    {
        "id": "T22",
        "shard": 62,
        "job_id": 138749758574,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 306,
        "historical_col": 17,
        "telemetry_log": "crates__worker__src__main.rs_line_306_col_17.log",
        "root_cause": "worker_subprocess_startup_wait",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 293,
        "head_col": 17,
        "head_anchor": "|| symbolic_start.is_some()",
    },
    {
        "id": "T23",
        "shard": 61,
        "job_id": 138749758446,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 307,
        "historical_col": 17,
        "telemetry_log": "crates__worker__src__main.rs_line_307_col_17.log",
        "root_cause": "worker_subprocess_startup_wait",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 294,
        "head_col": 17,
        "head_anchor": "|| symbolic_end.is_some()",
    },
    {
        "id": "T24",
        "shard": 11,
        "job_id": 138749742089,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 498,
        "historical_col": 13,
        "telemetry_log": "crates__worker__src__main.rs_line_498_col_13.log",
        "root_cause": "worker_unit_socket_timeout",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 485,
        "head_col": 13,
        "head_anchor": "MsgType::HealthCheck => {",
    },
    {
        "id": "T25",
        "shard": 14,
        "job_id": 138749742364,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 549,
        "historical_col": 13,
        "telemetry_log": "crates__worker__src__main.rs_line_549_col_13.log",
        "root_cause": "worker_unit_socket_timeout",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 536,
        "head_col": 13,
        "head_anchor": "MsgType::EnqueueFragment => {",
    },
    {
        "id": "T26",
        "shard": 15,
        "job_id": 138749742284,
        "historical_file": "crates/worker/src/main.rs",
        "historical_line": 569,
        "historical_col": 13,
        "telemetry_log": "crates__worker__src__main.rs_line_569_col_13.log",
        "root_cause": "worker_unit_socket_timeout",
        "disposition": "replay",
        "head_file": "crates/worker/src/main.rs",
        "head_line": 556,
        "head_col": 13,
        "head_anchor": "MsgType::StealWork => {",
    },
]


def verify_manifest_and_anchors(root: Path) -> dict:
    """Offline structural check of all 26 entries and current HEAD anchors."""
    require(len(HISTORICAL_TIMEOUTS) == 26, "manifest must contain all 26 historical timeouts")
    ids = [entry["id"] for entry in HISTORICAL_TIMEOUTS]
    require(len(set(ids)) == 26, "duplicate timeout manifest ids")

    eliminated = [e for e in HISTORICAL_TIMEOUTS if e["disposition"] == "structurally_eliminated"]
    replayed = [e for e in HISTORICAL_TIMEOUTS if e["disposition"] == "replay"]
    require(len(eliminated) == 4, "expected exactly 4 structurally eliminated parser-index entries")
    require(len(replayed) == 22, "expected exactly 22 surviving replay entries")

    worker_main = (root / "crates/worker/src/main.rs").read_text(encoding="utf-8")
    require(
        "while let Some(arg) = args.next()" in worker_main,
        "worker CLI parser must remain monotonic via `while let Some(arg) = args.next()`",
    )
    require(
        "while i < args.len()" not in worker_main,
        "legacy indexed worker CLI loop must not reappear",
    )
    api_main = (root / "crates/api/src/main.rs").read_text(encoding="utf-8")
    require(
        "while let Some(arg) = args.next()" in api_main,
        "api CLI parser must remain monotonic via `while let Some(arg) = args.next()`",
    )

    file_cache = {}
    unique_coords = set()
    for entry in replayed:
        rel = entry["head_file"]
        if rel not in file_cache:
            file_cache[rel] = (root / rel).read_text(encoding="utf-8").splitlines()
        lines = file_cache[rel]
        ln = entry["head_line"]
        require(1 <= ln <= len(lines), f"{entry['id']}: head_line {ln} out of range for {rel}")
        actual_line = lines[ln - 1].strip()
        require(
            actual_line == entry["head_anchor"],
            f"{entry['id']}: anchor mismatch at {rel}:{ln}: got {actual_line!r}, expected {entry['head_anchor']!r}",
        )
        unique_coords.add((rel, ln, entry["head_col"]))

    require(len(unique_coords) == 21, f"expected 21 unique (file, line, col) sites, got {len(unique_coords)}")
    return {
        "historical_run_id": HISTORICAL_RUN_ID,
        "historical_snapshot": HISTORICAL_SNAPSHOT,
        "total_historical_timeouts": len(HISTORICAL_TIMEOUTS),
        "structurally_eliminated_count": len(eliminated),
        "replayed_entry_count": len(replayed),
        "unique_replay_coordinates": len(unique_coords),
        "anchors_verified": True,
    }


def select_matching_candidates(all_candidates: list) -> tuple[list, dict]:
    """Match cargo-mutants 27.1.0 listed candidates to the 21 surviving coordinates."""
    by_coord: dict[tuple[str, int, int], list] = {}
    for cand in all_candidates:
        span_start = cand["span"]["start"]
        coord = (cand["file"], int(span_start["line"]), int(span_start["column"]))
        by_coord.setdefault(coord, []).append(cand)

    # Verify zero `+=` mutations remain in `crates/worker/src/main.rs::main`
    for cand in all_candidates:
        if cand["file"] == "crates/worker/src/main.rs":
            fn_name = (cand.get("function") or {}).get("function_name", "")
            if fn_name == "main" and "+=" in cand.get("name", ""):
                raise SystemExit(
                    f"unexpected manual-index `+=` mutant in worker main(): {cand['name']}"
                )

    selected = []
    seen_names = set()
    coord_to_names: dict[tuple[str, int, int], list[str]] = {}
    for entry in HISTORICAL_TIMEOUTS:
        if entry["disposition"] != "replay":
            continue
        coord = (entry["head_file"], entry["head_line"], entry["head_col"])
        matches = by_coord.get(coord, [])
        require(
            matches,
            f"{entry['id']}: no cargo-mutants candidate found at {coord[0]}:{coord[1]}:{coord[2]}",
        )
        if coord == ("crates/inference/src/bin/bml-layer-worker.rs", 55, 49):
            require(
                len(matches) >= 2,
                "expected at least 2 operator mutants at bml-layer-worker.rs:55:49 (shards 25 & 26)",
            )
        coord_to_names[coord] = [m["name"] for m in matches]
        for m in matches:
            if m["name"] not in seen_names:
                seen_names.add(m["name"])
                selected.append(m)

    return selected, coord_to_names


def build_exact_regex(selected_names: list[str]) -> str:
    require(bool(selected_names), "selected_names must not be empty")
    # Escape regex metacharacters cleanly (keep literal spaces unescaped for Rust regex readability).
    escaped = [re.escape(name).replace(r"\ ", " ") for name in selected_names]
    return "^(?:" + "|".join(escaped) + ")$"


def summarize_correspondence(outcomes_data: dict, selected_names: list[str], coord_to_names: dict) -> dict:
    """Join cargo-mutants outcomes.json back to all 26 historical Timeout entries."""
    outcomes = outcomes_data.get("outcomes", [])
    baseline_row = None
    by_name = {}
    for row in outcomes:
        scenario = row.get("scenario")
        if scenario == "Baseline":
            baseline_row = row
        elif isinstance(scenario, dict) and "Mutant" in scenario:
            name = scenario["Mutant"]["name"]
            require(name not in by_name, f"duplicate outcome for {name}")
            by_name[name] = row

    require(baseline_row is not None and baseline_row.get("summary") == "Success",
            "missing or failed unmutated baseline in outcomes.json")
    require(set(by_name.keys()) == set(selected_names),
            "executed mutant outcomes do not match exact selected set")

    counts: dict[str, int] = {}
    max_test_seconds = 0.0
    max_build_seconds = 0.0
    for row in by_name.values():
        summary = row["summary"]
        counts[summary] = counts.get(summary, 0) + 1
        for phase in row.get("phase_results", []):
            dur = float(phase.get("duration", 0.0))
            if phase.get("phase") == "Test":
                max_test_seconds = max(max_test_seconds, dur)
            elif phase.get("phase") == "Build":
                max_build_seconds = max(max_build_seconds, dur)

    correspondence = []
    for entry in HISTORICAL_TIMEOUTS:
        rec = dict(entry)
        if entry["disposition"] == "structurally_eliminated":
            rec["head_status"] = "structurally_eliminated"
            rec["replayed_mutants"] = []
        else:
            coord = (entry["head_file"], entry["head_line"], entry["head_col"])
            names = coord_to_names[coord]
            mutant_records = []
            for name in names:
                row = by_name[name]
                build_s = sum(
                    float(p.get("duration", 0.0))
                    for p in row.get("phase_results", [])
                    if p.get("phase") == "Build"
                )
                test_s = sum(
                    float(p.get("duration", 0.0))
                    for p in row.get("phase_results", [])
                    if p.get("phase") == "Test"
                )
                mutant_records.append({
                    "name": name,
                    "summary": row["summary"],
                    "build_seconds": round(build_s, 3),
                    "test_seconds": round(test_s, 3),
                })
            all_caught = all(m["summary"] == "CaughtMutant" for m in mutant_records)
            rec["head_status"] = "caught" if all_caught else "not_all_caught"
            rec["replayed_mutants"] = mutant_records
        correspondence.append(rec)

    all_resolved = all(
        c["head_status"] in ("caught", "structurally_eliminated")
        for c in correspondence
    )
    return {
        "baseline_summary": baseline_row["summary"],
        "counts": counts,
        "replayed_mutant_count": len(selected_names),
        "max_build_seconds": round(max_build_seconds, 3),
        "max_test_seconds": round(max_test_seconds, 3),
        "all_26_historical_timeouts_resolved": all_resolved,
        "correspondence": correspondence,
    }


def run_replays(root: Path, output_path: Path, jobs: int, test_timeout: int, build_timeout: int) -> dict:
    check = verify_manifest_and_anchors(root)
    version = subprocess.check_output(["cargo", "mutants", "--version"], cwd=root, text=True).strip()
    require(version == f"cargo-mutants {TOOL_VERSION}", f"unexpected cargo-mutants version: {version}")
    rustc = subprocess.check_output(["rustc", "-vV"], cwd=root, text=True).strip()
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()

    out_dir = output_path.parent / "timeout-replays-mutants-out"
    require(not out_dir.exists(), f"stale mutation output directory exists: {out_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    list_cmd = ["cargo", "mutants", "--workspace", "--cargo-arg=--locked", "--list", "--json"]
    listed = subprocess.run(list_cmd, cwd=root, capture_output=True, text=True, check=True)
    all_candidates = json.loads(listed.stdout)
    selected, coord_to_names = select_matching_candidates(all_candidates)
    selected_names = [m["name"] for m in selected]
    regex = build_exact_regex(selected_names)
    file_args = []
    for rel in sorted({entry["head_file"] for entry in HISTORICAL_TIMEOUTS if entry["disposition"] == "replay"}):
        file_args.extend(["--file", rel])
    filter_args = [*file_args, "--re", regex, "--exclude-re", "delete field "]

    # Confirm all 30 target mutants are selected before running tests
    verify_list_cmd = [*list_cmd, *filter_args]
    filtered = subprocess.run(verify_list_cmd, cwd=root, capture_output=True, text=True, check=True)
    filtered_candidates = json.loads(filtered.stdout)
    filtered_names = [m["name"] for m in filtered_candidates]
    missing = sorted(set(selected_names) - set(filtered_names))
    extra = sorted(set(filtered_names) - set(selected_names))
    require(not missing, f"--re selection missing target mutants: {missing}")
    require(
        all(": delete field " in name for name in extra),
        f"unexpected non-DeleteField extra mutants selected: {extra}",
    )
    require(len(filtered_names) == len(set(filtered_names)), "duplicate names in filtered selection")

    run_cmd = [
        "cargo", "mutants", "--workspace", "--cargo-arg=--locked",
        "--test-workspace", "true",
        "--jobs", str(jobs),
        "--timeout", str(test_timeout),
        "--build-timeout", str(build_timeout),
        "--output", str(out_dir),
        *filter_args,
    ]
    proc = subprocess.run(run_cmd, cwd=root)

    outcomes_file = out_dir / "mutants.out/outcomes.json"
    require(outcomes_file.exists(), f"missing outcomes file: {outcomes_file}")
    outcomes_data = json.loads(outcomes_file.read_text(encoding="utf-8"))
    summary = summarize_correspondence(outcomes_data, filtered_names, coord_to_names)

    report = {
        "schema_version": 1,
        "scope": "openspec-bml-1-0-release-6.2.45-historical-timeout-correspondence-and-replays",
        "disclaimer": (
            "Verifies all 26 historical Timeout outcomes from campaign #45479617529 "
            "(4 structurally eliminated + 22 surviving sites replayed under full workspace tests). "
            "Does NOT replace or authorize the full 64-shard mutation campaign required by 6.2."
        ),
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "head_revision": head_sha,
        "rustc": rustc,
        "cargo_mutants_version": TOOL_VERSION,
        "manifest_check": check,
        "command_argv": run_cmd,
        "command_exit_code": proc.returncode,
        "outcomes_sha256": file_digest(outcomes_file),
        **summary,
    }
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Enforce the original strict quality gate (rejects any Timeout, MissedMutant, or baseline failure)
    quality.mutations(outcomes_file)
    require(proc.returncode == 0, f"cargo-mutants exited with {proc.returncode}")
    require(summary["all_26_historical_timeouts_resolved"], "not all 26 historical timeouts resolved")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify the 26-entry manifest and HEAD anchors offline without running cargo-mutants")
    parser.add_argument("--output", type=Path, default=ROOT / "target/quality/timeout-replays-report.json",
                        help="Output JSON receipt path")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--build-timeout", type=int, default=600)
    args = parser.parse_args()

    if args.verify_only:
        info = verify_manifest_and_anchors(ROOT)
        print(json.dumps(info, indent=2))
        return 0

    report = run_replays(ROOT, args.output, args.jobs, args.timeout, args.build_timeout)
    print(
        f"Verified 26/26 historical timeouts: {report['manifest_check']['structurally_eliminated_count']} "
        f"structurally eliminated, {report['replayed_mutant_count']} replayed mutants "
        f"({report['counts']}, max_test_seconds={report['max_test_seconds']}s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
