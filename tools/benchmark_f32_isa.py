#!/usr/bin/env python3
"""Isolated BML F32 ISA benchmark, full logits/KV/IDs parity, and separate stock llama.cpp contrast.

OpenSpec `native-f32-isa-backends` tasks 3.2 and 3.3:
  1. Static ELF disassembly audit of the exact `bml-model` release binary (on Linux x86_64).
  2. Full bit-exact internal parity (all F32 logits, all committed K/V cache bits across
     every layer and position, and all token IDs/bytes) across `scalar`, `avx`, and
     `avx-packed` BEFORE any timing interpretation.
  3. Isolated BML ISA benchmark (`scalar` vs `avx` vs `avx-packed`) using the identical
     `bml-model` binary, GGUF, prompts/IDs, BOS/template policy, context, greedy sampling,
     pinned CPU core (`taskset -c`), and single thread, with cyclic alternating order,
     explicitly separated warmups, preparation vs execution separation, sustained decode
     excluding BOS/prompt/EOS, dispersion statistics, and per-process peak RSS.
  4. Strictly separate stock `llama.cpp` contrast (when `--reference` and `--llama-source`
     are provided): full logits/token parity check plus separate timing/RSS table with its
     own pinned revision, CMake ISA flags, and explicit methodological separation.

Never downloads a model. Exits with code 77 (`status: "not_run"`) if `--model` and
`BML_TEST_GGUF` are both absent.
"""

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_f32_isa_binary as isa_audit
import benchmark_inference as bench_common
import validate_inference as validation


ROOT = TOOLS_DIR.parent
DEFAULT_PROMPTS = ("Once upon a time", "Hello")
DEFAULT_PREDICT = 16
DEFAULT_CONTEXT = 128
DEFAULT_WARMUPS = 1
DEFAULT_REPETITIONS = 5
ISOLATED_VARIANTS = ("scalar", "avx", "avx-packed")

LLAMA_ISA_CMAKE_KEYS = (
    "CMAKE_BUILD_TYPE",
    "BUILD_SHARED_LIBS",
    "GGML_CPU",
    "GGML_NATIVE",
    "GGML_OPENMP",
    "GGML_BLAS",
    "GGML_CUDA",
    "GGML_VULKAN",
    "GGML_METAL",
    "GGML_AVX",
    "GGML_AVX2",
    "GGML_AVX512",
    "GGML_AVX512_BF16",
    "GGML_AVX512_VBMI",
    "GGML_AVX512_VNNI",
    "GGML_AVX_VNNI",
    "GGML_FMA",
    "GGML_F16C",
    "GGML_BMI2",
    "GGML_LLAMAFILE",
    "GGML_CPU_REPACK",
)


def parse_cpuinfo(text):
    """Extract CPU model name and relevant x86 ISA flags from /proc/cpuinfo."""
    model = None
    flags = set()
    for line in text.splitlines():
        if model is None and line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
        elif not flags and line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
    interesting = ("avx", "avx2", "fma", "f16c", "bmi2", "avx512f")
    return {
        "cpu_model": model,
        "cpu_flags_detected": {flag: (flag in flags) for flag in interesting} if flags else None,
    }


def parse_llama_cmake_flags(cache_text):
    """Extract build and ISA flags from a llama.cpp CMakeCache.txt."""
    wanted = set(LLAMA_ISA_CMAKE_KEYS)
    result = {}
    for line in cache_text.splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        left, value = line.split("=", 1)
        key = left.split(":", 1)[0]
        if key in wanted:
            result[key] = value
    return dict(sorted(result.items()))


def host_description(pinned_cpu_core, taskset_program):
    base = bench_common.system_description()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        parsed = parse_cpuinfo(cpuinfo.read_text())
        if parsed["cpu_model"]:
            base["cpu_model"] = parsed["cpu_model"]
        base["cpu_flags_detected"] = parsed["cpu_flags_detected"]
    else:
        base["cpu_flags_detected"] = None
    base["pinned_cpu_core"] = pinned_cpu_core
    base["taskset_program"] = str(taskset_program) if taskset_program else None
    return base


def summarize(values):
    """Compute dispersion metrics over measured samples (warmups must never enter)."""
    if not values or any(
        type(value) not in (int, float) or not math.isfinite(value) for value in values
    ):
        raise ValueError("statistics require nonempty finite numeric samples")
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "stddev_population": statistics.pstdev(values),
    }


def variant_order_for_round(variants, round_index):
    """Deterministic cyclic rotation so each variant leads equally across rounds."""
    if not variants:
        raise ValueError("variants must be nonempty")
    shift = round_index % len(variants)
    return list(variants[shift:]) + list(variants[:shift])


def sustained_decode_metrics(prompt_tokens, tokens, eos_id, prefill_ms, decode_ms):
    """Compute prefill and sustained decode metrics excluding BOS, prompt, and EOS."""
    prompt_count = len(prompt_tokens)
    generated_count = len(tokens)
    eos_generated = eos_id in tokens
    sustained_tokens = sum(1 for token in tokens if token != eos_id)
    prefill_tok_s = prompt_count * 1000.0 / prefill_ms
    if sustained_tokens > 0:
        decode_ms_per_token = decode_ms / sustained_tokens
        sustained_decode_tok_s = sustained_tokens * 1000.0 / decode_ms
    else:
        decode_ms_per_token = None
        sustained_decode_tok_s = None
    return {
        "prompt_token_count": prompt_count,
        "generated_token_count": generated_count,
        "eos_generated": eos_generated,
        "sustained_decode_tokens": sustained_tokens,
        "prefill_tokens_per_second": prefill_tok_s,
        "decode_ms_per_token": decode_ms_per_token,
        "sustained_decode_tokens_per_second": sustained_decode_tok_s,
    }


def build_bml_command(
    bml_bin,
    model_path,
    prompt,
    predict,
    context,
    variant,
    head_pack_bytes,
    include_logits=False,
):
    cmd = [
        str(bml_bin),
        "run",
        "--model",
        str(model_path),
        "--prompt",
        prompt,
        "--predict",
        str(predict),
        "--context",
        str(context),
    ]
    if include_logits:
        cmd.append("--logits")
    if variant == "scalar":
        cmd.extend(["--projection-backend", "scalar"])
    elif variant == "avx":
        cmd.extend(["--projection-backend", "avx"])
    elif variant == "avx-packed":
        cmd.extend(["--projection-backend", "avx", "--head-pack-bytes", str(head_pack_bytes)])
    else:
        raise ValueError(f"unknown BML ISA variant: {variant}")
    return cmd


def maybe_pin_command(command, cpu_core, taskset_program):
    if cpu_core is not None and taskset_program is not None:
        return [str(taskset_program), "-c", str(cpu_core), *command]
    return list(command)


def validate_bml_variant_output(output, expected_parity_output, variant, head_bytes, predict, context):
    """Verify generated output, backend selection, work counters, and head layout."""
    timing = bench_common.output_contract(output, "artifact", predict=predict, context=context)
    for field in ("prompt_tokens", "tokens", "eos_id", "text", "bytes"):
        if output[field] != expected_parity_output[field]:
            raise ValueError(
                f"{variant} {field} drifted from parity-verified reference during benchmark"
            )
    backend = output.get("projection_backend")
    if not isinstance(backend, dict):
        raise ValueError(f"{variant} missing projection_backend metadata")
    work = backend.get("work")
    if not isinstance(work, dict):
        raise ValueError(f"{variant} missing projection_backend.work")
    avx_groups = work.get("avx_vector_groups")
    if variant == "scalar":
        if backend.get("selected") != "scalar" or avx_groups != 0:
            raise ValueError(f"scalar run unexpectedly selected AVX or ran AVX groups: {backend}")
        if output.get("head_layout") is not None:
            raise ValueError("scalar run unexpectedly reported head_layout")
        prep_ms = 0.0
        head_alloc = 0
    else:
        if backend.get("selected") != "avx" or type(avx_groups) is not int or avx_groups <= 0:
            raise ValueError(f"{variant} did not execute AVX vector groups: {backend}")
        if variant == "avx":
            if output.get("head_layout") is not None:
                raise ValueError("row-major avx run unexpectedly reported head_layout")
            prep_ms = 0.0
            head_alloc = 0
        else:
            head_layout = output.get("head_layout")
            if not isinstance(head_layout, dict) or head_layout.get("selected") != "packed-four-rows":
                raise ValueError(f"avx-packed missing packed-four-rows head_layout: {head_layout}")
            if head_layout.get("allocated_bytes") != head_bytes:
                raise ValueError(
                    f"avx-packed allocated_bytes {head_layout.get('allocated_bytes')} != expected {head_bytes}"
                )
            prep_ms = float(head_layout["preparation_ms"])
            if not math.isfinite(prep_ms) or prep_ms < 0.0:
                raise ValueError(f"invalid preparation_ms: {prep_ms}")
            head_alloc = head_bytes
    return {
        "prefill_ms": timing["prefill_ms"],
        "decode_ms": timing["decode_ms"],
        "preparation_ms": prep_ms,
        "ttft_with_prep_ms": prep_ms + timing["prefill_ms"],
        "total_inference_ms": prep_ms + timing["prefill_ms"] + timing["decode_ms"],
        "head_allocated_bytes": head_alloc,
        "projection_backend": backend,
        "head_layout": output.get("head_layout"),
    }


def compute_relative_comparisons(summary_by_variant):
    """Compute honest speedups (including total_inference_ms with preparation_ms)."""
    comparisons = {}
    scalar = summary_by_variant.get("scalar")
    if not scalar:
        return comparisons

    def ratio(num, den):
        if num is None or den is None or den <= 0:
            return None
        return num / den

    for candidate_name in ("avx", "avx-packed"):
        cand = summary_by_variant.get(candidate_name)
        if not cand:
            continue
        s_tok = scalar["sustained_decode_tokens_per_second"]["mean"] if scalar["sustained_decode_tokens_per_second"] else None
        c_tok = cand["sustained_decode_tokens_per_second"]["mean"] if cand["sustained_decode_tokens_per_second"] else None
        s_total = scalar["total_inference_ms"]["mean"]
        c_total = cand["total_inference_ms"]["mean"]
        s_prefill = scalar["prefill_ms"]["mean"]
        c_prefill = cand["prefill_ms"]["mean"]
        s_decode = scalar["decode_ms"]["mean"]
        c_decode = cand["decode_ms"]["mean"]
        total_speedup = ratio(s_total, c_total)
        comparisons[f"{candidate_name}_vs_scalar"] = {
            "sustained_decode_tok_s_ratio": ratio(c_tok, s_tok),
            "decode_speedup": ratio(s_decode, c_decode),
            "prefill_speedup": ratio(s_prefill, c_prefill),
            "total_inference_speedup_including_prep": total_speedup,
            "net_benefit_including_prep": (total_speedup is not None and total_speedup > 1.0),
        }

    if "avx" in summary_by_variant and "avx-packed" in summary_by_variant:
        avx = summary_by_variant["avx"]
        packed = summary_by_variant["avx-packed"]
        total_speedup = ratio(avx["total_inference_ms"]["mean"], packed["total_inference_ms"]["mean"])
        comparisons["avx_packed_vs_avx"] = {
            "decode_speedup": ratio(avx["decode_ms"]["mean"], packed["decode_ms"]["mean"]),
            "prefill_speedup": ratio(avx["prefill_ms"]["mean"], packed["prefill_ms"]["mean"]),
            "total_inference_speedup_including_prep": total_speedup,
            "net_benefit_including_prep": (total_speedup is not None and total_speedup > 1.0),
        }
    return comparisons


def audit_bml_binary(bml_bin):
    """Run static ELF disassembly audit on the exact executed bml-model binary on Linux x86_64."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return {
            "status": "skipped_non_linux_x86_64",
            "host_system": platform.system(),
            "host_machine": platform.machine(),
        }
    binary_bytes = bml_bin.read_bytes()
    nm_output = subprocess.check_output(
        ["nm", "-S", "--defined-only", "--demangle", str(bml_bin)],
        text=True,
    )
    objdump_output = subprocess.check_output(
        ["objdump", "-d", "--no-show-raw-insn", "--demangle", str(bml_bin)],
        text=True,
    )
    result = isa_audit.audit_disassembly(binary_bytes, nm_output, objdump_output)
    return {
        "status": "passed",
        "binary_sha256": validation.sha256(bml_bin),
        **result,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.environ.get("BML_TEST_GGUF"))
    parser.add_argument("--expected-model-sha256")
    parser.add_argument("--bml", type=Path, default=ROOT / "target/release/bml-model")
    parser.add_argument(
        "--parity-bin",
        type=Path,
        default=ROOT / "target/release/examples/native_f32_isa_parity",
    )
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--llama-source", type=Path)
    parser.add_argument("--prompts", nargs="+", default=list(DEFAULT_PROMPTS))
    parser.add_argument("--predict", type=int, default=DEFAULT_PREDICT)
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT)
    parser.add_argument("--warmups", type=int, default=DEFAULT_WARMUPS)
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS)
    parser.add_argument("--cpu-core", type=int, default=0)
    parser.add_argument("--allow-scalar-only", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "target/quality/f32-isa-benchmark-work")
    parser.add_argument("--output", type=Path, default=ROOT / "target/quality/f32-isa-benchmark/report.json")
    parser.add_argument("--timeout", type=float, default=180.0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.model is None:
        print(
            json.dumps(
                {
                    "status": "not_run",
                    "reason": "provide --model or BML_TEST_GGUF; no model is downloaded",
                }
            )
        )
        return 77

    if args.predict <= 0 or args.context < 16 or args.warmups < 0 or args.repetitions <= 0:
        raise ValueError("predict > 0, context >= 16, warmups >= 0, repetitions > 0 required")
    bench_common.positive_number(args.timeout, "timeout")
    if (args.reference is None) != (args.llama_source is None):
        raise ValueError("supply both --reference and --llama-source, or neither")

    model = args.model.resolve(strict=True)
    bml_bin = args.bml.resolve(strict=True)
    parity_bin = args.parity_bin.resolve(strict=True)
    reference_bin = args.reference.resolve(strict=True) if args.reference else None
    llama_source = args.llama_source.resolve(strict=True) if args.llama_source else None

    model_sha256 = validation.sha256(model)
    if args.expected_model_sha256 and model_sha256 != args.expected_model_sha256.lower():
        raise ValueError(
            f"model SHA-256 mismatch: expected {args.expected_model_sha256.lower()}, got {model_sha256}"
        )

    snapshot = {
        model: model_sha256,
        bml_bin: validation.sha256(bml_bin),
        parity_bin: validation.sha256(parity_bin),
        Path(__file__).resolve(): validation.sha256(Path(__file__).resolve()),
        Path(isa_audit.__file__).resolve(): validation.sha256(Path(isa_audit.__file__).resolve()),
        Path(bench_common.__file__).resolve(): validation.sha256(Path(bench_common.__file__).resolve()),
        Path(validation.__file__).resolve(): validation.sha256(Path(validation.__file__).resolve()),
    }

    reference_build = None
    llama_cmake_flags = None
    if reference_bin is not None and llama_source is not None:
        if (
            validation.revision(llama_source) != validation.REFERENCE_COMMIT
            or validation.working_tree_dirty(llama_source)
        ):
            raise ValueError("llama.cpp reference checkout must be clean and pinned to expected commit")
        reference_build = validation.reference_manifest(llama_source, reference_bin)
        cache_path = llama_source / "build/CMakeCache.txt"
        llama_cmake_flags = parse_llama_cmake_flags(cache_path.read_text()) if cache_path.is_file() else {}
        snapshot[reference_bin] = validation.sha256(reference_bin)
        snapshot[reference_bin.with_suffix(".build.json")] = validation.sha256(
            reference_bin.with_suffix(".build.json")
        )
        snapshot[ROOT / "tools/llama_reference.cpp"] = validation.sha256(
            ROOT / "tools/llama_reference.cpp"
        )
        for lib_name in reference_build["libraries_sha256"]:
            lib_path = llama_source / lib_name
            snapshot[lib_path] = validation.sha256(lib_path)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    time_program = Path("/usr/bin/time") if Path("/usr/bin/time").is_file() else None
    taskset_path = shutil.which("taskset")
    taskset_program = Path(taskset_path) if (taskset_path and platform.system() == "Linux") else None
    pinned_core = args.cpu_core if taskset_program is not None else None

    rustc_version = subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, text=True).strip()

    # Stage 1: Static ELF disassembly audit of the exact bml-model binary
    disassembly_audit = audit_bml_binary(bml_bin)

    # Stage 2: Complete bit-exact logits + KV cache + token IDs parity across variants
    internal_parity = []
    parity_by_prompt = {}
    head_bytes = None
    active_variants = None
    for prompt_index, prompt in enumerate(args.prompts):
        parity_cmd = [
            str(parity_bin),
            "--model",
            str(model),
            "--prompt",
            prompt,
            "--predict",
            str(args.predict),
            "--context",
            str(args.context),
            "--head-pack-bytes",
            "auto",
        ]
        if not args.allow_scalar_only:
            parity_cmd.append("--require-avx")
        parity_cmd = maybe_pin_command(parity_cmd, pinned_core, taskset_program)
        parity_out = validation.invoke(
            parity_cmd,
            args.work_dir / f"parity-prompt-{prompt_index}",
            args.timeout,
        )
        if not parity_out.get("all_bit_exact"):
            raise ValueError(f"bit-exact internal parity failed for prompt {prompt!r}")
        if head_bytes is None:
            head_bytes = parity_out["head_bytes"]
        variant_names = tuple(v["variant"] for v in parity_out["variants"])
        if not args.allow_scalar_only and variant_names != ISOLATED_VARIANTS:
            raise ValueError(f"expected variants {ISOLATED_VARIANTS}, got {variant_names}")
        if active_variants is None:
            active_variants = variant_names
        elif active_variants != variant_names:
            raise ValueError("inconsistent variants across prompts")
        scalar_entry = parity_out["variants"][0]
        parity_by_prompt[prompt] = {
            "prompt_tokens": scalar_entry["prompt_tokens"],
            "tokens": scalar_entry["tokens"],
            "eos_id": scalar_entry["eos_id"],
            "text": scalar_entry["text"],
            "bytes": scalar_entry["bytes"],
        }
        internal_parity.append({"prompt": prompt, "parity": parity_out})

    # Stage 3: Isolated BML ISA Benchmark Matrix (scalar vs avx vs avx-packed)
    iso_samples = []
    for prompt_index, prompt in enumerate(args.prompts):
        expected_out = parity_by_prompt[prompt]
        for round_index in range(args.warmups + args.repetitions):
            order = variant_order_for_round(active_variants, round_index)
            runs = {}
            for variant in order:
                raw_cmd = build_bml_command(
                    bml_bin,
                    model,
                    prompt,
                    args.predict,
                    args.context,
                    variant,
                    head_bytes,
                    include_logits=False,
                )
                pinned_cmd = maybe_pin_command(raw_cmd, pinned_core, taskset_program)
                prefix = args.work_dir / f"iso-p{prompt_index}-r{round_index}-{variant}"
                output, run_meta = bench_common.measure(pinned_cmd, prefix, args.timeout, time_program)
                checked = validate_bml_variant_output(
                    output, expected_out, variant, head_bytes, args.predict, args.context
                )
                decode_stats = sustained_decode_metrics(
                    output["prompt_tokens"],
                    output["tokens"],
                    output["eos_id"],
                    checked["prefill_ms"],
                    checked["decode_ms"],
                )
                runs[variant] = {
                    **run_meta,
                    **checked,
                    **decode_stats,
                }
            iso_samples.append(
                {
                    "prompt": prompt,
                    "prompt_index": prompt_index,
                    "round": round_index,
                    "warmup": round_index < args.warmups,
                    "variant_order": order,
                    "output_matches_verified_parity": True,
                    "runs": runs,
                }
            )

    iso_summary = []
    metric_keys = (
        "preparation_ms",
        "prefill_ms",
        "ttft_with_prep_ms",
        "decode_ms",
        "total_inference_ms",
        "wall_ms",
        "monotonic_wall_ms",
        "max_rss_kib",
        "prefill_tokens_per_second",
        "decode_ms_per_token",
        "sustained_decode_tokens_per_second",
    )
    for prompt in args.prompts:
        measured = [
            sample
            for sample in iso_samples
            if sample["prompt"] == prompt and not sample["warmup"]
        ]
        by_variant = {}
        for variant in active_variants:
            metrics = {}
            for key in metric_keys:
                values = [sample["runs"][variant][key] for sample in measured]
                metrics[key] = None if any(v is None for v in values) else summarize(values)
            sample0 = measured[0]["runs"][variant]
            by_variant[variant] = {
                **metrics,
                "prompt_token_count": sample0["prompt_token_count"],
                "generated_token_count": sample0["generated_token_count"],
                "eos_generated": sample0["eos_generated"],
                "sustained_decode_tokens": sample0["sustained_decode_tokens"],
                "head_allocated_bytes": sample0["head_allocated_bytes"],
                "selected_backend": sample0["projection_backend"]["selected"],
                "work": sample0["projection_backend"]["work"],
            }
        iso_summary.append(
            {
                "prompt": prompt,
                "prompt_tokens": parity_by_prompt[prompt]["prompt_tokens"],
                "generated_tokens": parity_by_prompt[prompt]["tokens"],
                "variants": by_variant,
                "relative_comparisons": compute_relative_comparisons(by_variant),
            }
        )

    # Stage 4: Strictly separate stock llama.cpp contrast (parity + separate timing/RSS)
    llama_contrast = None
    if reference_bin is not None and llama_source is not None:
        ref_parity_cases = []
        ref_samples = []
        for prompt_index, prompt in enumerate(args.prompts):
            ref_logits_cmd = maybe_pin_command(
                [
                    str(reference_bin),
                    "--model",
                    str(model),
                    "--prompt",
                    prompt,
                    "--predict",
                    str(args.predict),
                    "--context",
                    str(args.context),
                    "--logits",
                ],
                pinned_core,
                taskset_program,
            )
            ref_logits_out = validation.invoke(
                ref_logits_cmd,
                args.work_dir / f"llama-parity-p{prompt_index}-ref",
                args.timeout,
            )
            eos_id = ref_logits_out["eos_id"]
            bml_comparisons = {}
            for variant in active_variants:
                bml_logits_cmd = maybe_pin_command(
                    build_bml_command(
                        bml_bin,
                        model,
                        prompt,
                        args.predict,
                        args.context,
                        variant,
                        head_bytes,
                        include_logits=True,
                    ),
                    pinned_core,
                    taskset_program,
                )
                bml_logits_out = validation.invoke(
                    bml_logits_cmd,
                    args.work_dir / f"llama-parity-p{prompt_index}-{variant}",
                    args.timeout,
                )
                cmp_res = validation.compare(
                    ref_logits_out,
                    bml_logits_out,
                    predict=args.predict,
                    eos_id=eos_id,
                    context=args.context,
                )
                if not cmp_res["passed"]:
                    raise ValueError(
                        f"BML {variant} failed logits/token parity against stock llama.cpp for {prompt!r}: {cmp_res['errors']}"
                    )
                bml_comparisons[variant] = cmp_res
            ref_parity_cases.append(
                {
                    "prompt": prompt,
                    "passed": all(c["passed"] for c in bml_comparisons.values()),
                    "bml_variants": bml_comparisons,
                }
            )

            # Separate timing runs for stock llama.cpp (same warmups/repetitions/CPU pin)
            for round_index in range(args.warmups + args.repetitions):
                ref_bench_cmd = maybe_pin_command(
                    [
                        str(reference_bin),
                        "--model",
                        str(model),
                        "--prompt",
                        prompt,
                        "--predict",
                        str(args.predict),
                        "--context",
                        str(args.context),
                    ],
                    pinned_core,
                    taskset_program,
                )
                prefix = args.work_dir / f"llama-bench-p{prompt_index}-r{round_index}"
                ref_out, ref_meta = bench_common.measure(ref_bench_cmd, prefix, args.timeout, time_program)
                ref_timing = bench_common.output_contract(
                    ref_out, "reference", predict=args.predict, context=args.context
                )
                for field in ("prompt_tokens", "tokens", "eos_id", "text", "bytes"):
                    if ref_out[field] != parity_by_prompt[prompt][field]:
                        raise ValueError(
                            f"stock llama.cpp {field} differed from parity-verified output on {prompt!r}"
                        )
                decode_stats = sustained_decode_metrics(
                    ref_out["prompt_tokens"],
                    ref_out["tokens"],
                    ref_out["eos_id"],
                    ref_timing["prefill_ms"],
                    ref_timing["decode_ms"],
                )
                ref_samples.append(
                    {
                        "prompt": prompt,
                        "prompt_index": prompt_index,
                        "round": round_index,
                        "warmup": round_index < args.warmups,
                        "run": {
                            **ref_meta,
                            **ref_timing,
                            **decode_stats,
                            "reference_runtime": ref_out["reference"],
                        },
                    }
                )

        ref_summary = []
        ref_metric_keys = (
            "prefill_ms",
            "decode_ms",
            "wall_ms",
            "monotonic_wall_ms",
            "max_rss_kib",
            "prefill_tokens_per_second",
            "decode_ms_per_token",
            "sustained_decode_tokens_per_second",
        )
        for prompt in args.prompts:
            measured = [
                sample
                for sample in ref_samples
                if sample["prompt"] == prompt and not sample["warmup"]
            ]
            metrics = {}
            for key in ref_metric_keys:
                values = [sample["run"][key] for sample in measured]
                metrics[key] = None if any(v is None for v in values) else summarize(values)
            sample0 = measured[0]["run"]
            ref_summary.append(
                {
                    "prompt": prompt,
                    "prompt_token_count": sample0["prompt_token_count"],
                    "generated_token_count": sample0["generated_token_count"],
                    "eos_generated": sample0["eos_generated"],
                    "sustained_decode_tokens": sample0["sustained_decode_tokens"],
                    "metrics": metrics,
                }
            )

        llama_contrast = {
            "separation_notice": (
                "Stock llama.cpp is reported strictly separately from BML's isolated ISA matrix. "
                "It uses its own C++ runtime, GGML tensor kernels, and CMake ISA build flags "
                "(e.g., AVX2/FMA/F16C/BMI2/llamafile when enabled). Performance differences vs BML "
                "must NOT be attributed exclusively to AVX2."
            ),
            "reference": {
                "revision": validation.REFERENCE_COMMIT,
                "binary_sha256": snapshot[reference_bin],
                "oracle_source_sha256": snapshot[ROOT / "tools/llama_reference.cpp"],
                "build_manifest": reference_build,
                "cmake_isa_and_build_flags": llama_cmake_flags,
                "threads": 1,
                "kv_dtype": "f32",
                "flash_attention": False,
                "weight_repacking": False,
            },
            "tolerance": {
                "absolute": validation.ABSOLUTE_TOLERANCE,
                "relative": validation.RELATIVE_TOLERANCE,
                "formula": "abs(actual - reference) <= absolute + relative * abs(reference)",
            },
            "parity": ref_parity_cases,
            "summary": ref_summary,
            "samples": ref_samples,
        }

    provenance_errors = validation.changed_files(snapshot)
    if llama_source is not None and (
        validation.revision(llama_source) != validation.REFERENCE_COMMIT
        or validation.working_tree_dirty(llama_source)
    ):
        provenance_errors.append("llama.cpp source changed during benchmark")
    if provenance_errors:
        raise ValueError(f"benchmark inputs mutated during execution: {provenance_errors}")

    report = {
        "schema_version": 1,
        "status": "passed",
        "scope": "OpenSpec native-f32-isa-backends tasks 3.2 and 3.3",
        "measured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bml": {
            "revision": validation.revision(ROOT),
            "working_tree_dirty": validation.working_tree_dirty(ROOT),
            "rustc": rustc_version,
            "bml_model_binary_sha256": snapshot[bml_bin],
            "parity_binary_sha256": snapshot[parity_bin],
        },
        "model": {
            "path": str(model),
            "bytes": model.stat().st_size,
            "sha256": model_sha256,
            "head_bytes": head_bytes,
        },
        "host": host_description(pinned_core, taskset_program),
        "protocol": {
            "prompts": list(args.prompts),
            "bos_template_policy": "add_bos=true, no chat template (raw prompt tokenization)",
            "sampling": "greedy (temp=0, lowest token ID tie-break)",
            "context": args.context,
            "predict": args.predict,
            "warmups_per_prompt_per_variant": args.warmups,
            "measured_repetitions_per_prompt_per_variant": args.repetitions,
            "cpu_threads_per_engine": 1,
            "pinned_cpu_core": pinned_core,
            "variant_order_policy": "cyclic rotation per round across isolated BML variants",
            "sustained_decode_policy": "excludes BOS, prompt tokens, and EOS from decode token count",
            "wall_source": (
                "/usr/bin/time %e (10 ms resolution)"
                if time_program
                else "Python perf_counter around child process"
            ),
            "rss_source": (
                "/usr/bin/time %M (per-process peak RSS in KiB)"
                if time_program
                else "os.wait4(child_pid).ru_maxrss"
            ),
            "statistics": "count/mean/median/min/max/stddev_population (warmups strictly excluded)",
        },
        "disassembly_audit": disassembly_audit,
        "internal_bit_exact_parity": internal_parity,
        "isolated_isa_matrix": {
            "variants": list(active_variants),
            "summary": iso_summary,
            "samples": iso_samples,
        },
        "stock_llama_cpp_contrast": llama_contrast,
        "provenance_errors": provenance_errors,
        "input_sha256": {str(path): digest for path, digest in snapshot.items()},
    }

    validation.write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": "passed",
                "report": str(args.output),
                "variants": list(active_variants),
                "prompts": len(args.prompts),
                "measured_rounds_per_prompt": args.repetitions,
                "stock_llama_cpp_included": llama_contrast is not None,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
