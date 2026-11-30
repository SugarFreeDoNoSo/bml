#!/usr/bin/env python3
"""Offline unit tests for tools/benchmark_f32_isa.py."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import benchmark_f32_isa as mod


class BenchmarkF32IsaTests(unittest.TestCase):
    def test_missing_model_returns_not_run_77(self):
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(buf):
            code = mod.main([])
        self.assertEqual(code, 77)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "not_run")
        self.assertIn("no model is downloaded", payload["reason"])

    def test_parse_cpuinfo_extracts_model_and_isa_flags(self):
        sample = (
            "processor\t: 0\n"
            "model name\t: AMD EPYC 7763 64-Core Processor\n"
            "flags\t\t: fpu sse sse2 avx f16c avx2 bmi2 fma\n"
        )
        parsed = mod.parse_cpuinfo(sample)
        self.assertEqual(parsed["cpu_model"], "AMD EPYC 7763 64-Core Processor")
        self.assertEqual(
            parsed["cpu_flags_detected"],
            {
                "avx": True,
                "avx2": True,
                "fma": True,
                "f16c": True,
                "bmi2": True,
                "avx512f": False,
            },
        )

    def test_parse_llama_cmake_flags_extracts_build_and_isa_keys(self):
        cache = (
            "# Comment line\n"
            "// Another comment\n"
            "CMAKE_BUILD_TYPE:STRING=Release\n"
            "GGML_AVX:BOOL=ON\n"
            "GGML_AVX2:BOOL=ON\n"
            "GGML_FMA:BOOL=ON\n"
            "GGML_NATIVE:BOOL=OFF\n"
            "UNRELATED_KEY:STRING=ignore\n"
        )
        flags = mod.parse_llama_cmake_flags(cache)
        self.assertEqual(
            flags,
            {
                "CMAKE_BUILD_TYPE": "Release",
                "GGML_AVX": "ON",
                "GGML_AVX2": "ON",
                "GGML_FMA": "ON",
                "GGML_NATIVE": "OFF",
            },
        )

    def test_variant_order_rotates_cyclically(self):
        variants = ("scalar", "avx", "avx-packed")
        self.assertEqual(mod.variant_order_for_round(variants, 0), ["scalar", "avx", "avx-packed"])
        self.assertEqual(mod.variant_order_for_round(variants, 1), ["avx", "avx-packed", "scalar"])
        self.assertEqual(mod.variant_order_for_round(variants, 2), ["avx-packed", "scalar", "avx"])
        self.assertEqual(mod.variant_order_for_round(variants, 3), ["scalar", "avx", "avx-packed"])

    def test_sustained_decode_excludes_bos_prompt_and_eos(self):
        # Prompt has BOS + 3 tokens (4 total); 16 generated tokens with no EOS.
        normal = mod.sustained_decode_metrics([1, 9038, 2501, 263], list(range(10, 26)), 2, 40.0, 160.0)
        self.assertEqual(normal["prompt_token_count"], 4)
        self.assertEqual(normal["generated_token_count"], 16)
        self.assertFalse(normal["eos_generated"])
        self.assertEqual(normal["sustained_decode_tokens"], 16)
        self.assertAlmostEqual(normal["prefill_tokens_per_second"], 100.0)
        self.assertAlmostEqual(normal["decode_ms_per_token"], 10.0)
        self.assertAlmostEqual(normal["sustained_decode_tokens_per_second"], 100.0)

        # Generation stops early at EOS (id=2): EOS must NOT count as sustained decode token.
        with_eos = mod.sustained_decode_metrics([1, 15043], [10, 11, 12, 2], 2, 20.0, 60.0)
        self.assertTrue(with_eos["eos_generated"])
        self.assertEqual(with_eos["generated_token_count"], 4)
        self.assertEqual(with_eos["sustained_decode_tokens"], 3)
        self.assertAlmostEqual(with_eos["decode_ms_per_token"], 20.0)
        self.assertAlmostEqual(with_eos["sustained_decode_tokens_per_second"], 50.0)

        # Single EOS token only -> 0 sustained decode tokens.
        only_eos = mod.sustained_decode_metrics([1], [2], 2, 10.0, 10.0)
        self.assertTrue(only_eos["eos_generated"])
        self.assertEqual(only_eos["sustained_decode_tokens"], 0)
        self.assertIsNone(only_eos["decode_ms_per_token"])
        self.assertIsNone(only_eos["sustained_decode_tokens_per_second"])

    def test_validate_bml_variant_output_enforces_selection_and_layout(self):
        expected = {
            "prompt_tokens": [1, 15043],
            "tokens": [29892, 2787],
            "eos_id": 2,
            "text": ", world",
            "bytes": list(b", world"),
        }
        scalar_out = {
            **expected,
            "prefill_ms": 12.0,
            "decode_ms": 20.0,
            "projection_backend": {
                "requested": "scalar",
                "selected": "scalar",
                "work": {"avx_vector_groups": 0, "scalar_tail_rows": 0, "non_f32_fallback_calls": 0},
            },
        }
        res_s = mod.validate_bml_variant_output(scalar_out, expected, "scalar", 4096, 2, 16)
        self.assertEqual(res_s["preparation_ms"], 0.0)
        self.assertEqual(res_s["head_allocated_bytes"], 0)

        packed_out = {
            **expected,
            "prefill_ms": 10.0,
            "decode_ms": 14.0,
            "projection_backend": {
                "requested": "avx",
                "selected": "avx",
                "work": {"avx_vector_groups": 32, "scalar_tail_rows": 0, "non_f32_fallback_calls": 0},
            },
            "head_layout": {
                "selected": "packed-four-rows",
                "budget_bytes": 4096,
                "allocated_bytes": 4096,
                "preparation_ms": 5.5,
            },
        }
        res_p = mod.validate_bml_variant_output(packed_out, expected, "avx-packed", 4096, 2, 16)
        self.assertAlmostEqual(res_p["preparation_ms"], 5.5)
        self.assertAlmostEqual(res_p["ttft_with_prep_ms"], 15.5)
        self.assertAlmostEqual(res_p["total_inference_ms"], 29.5)

        # Reject scalar run claiming AVX groups.
        bad_scalar = json.loads(json.dumps(scalar_out))
        bad_scalar["projection_backend"]["work"]["avx_vector_groups"] = 4
        with self.assertRaises(ValueError):
            mod.validate_bml_variant_output(bad_scalar, expected, "scalar", 4096, 2, 16)

        # Reject packed run with mismatched allocation bytes.
        bad_packed = json.loads(json.dumps(packed_out))
        bad_packed["head_layout"]["allocated_bytes"] = 2048
        with self.assertRaises(ValueError):
            mod.validate_bml_variant_output(bad_packed, expected, "avx-packed", 4096, 2, 16)

        # Reject drifted generated tokens.
        drifted = json.loads(json.dumps(scalar_out))
        drifted["tokens"] = [29892, 9999]
        with self.assertRaises(ValueError):
            mod.validate_bml_variant_output(drifted, expected, "scalar", 4096, 2, 16)

    def test_relative_comparisons_preserve_no_net_benefit_with_prep(self):
        summary = {
            "scalar": {
                "prefill_ms": {"mean": 20.0},
                "decode_ms": {"mean": 100.0},
                "total_inference_ms": {"mean": 120.0},
                "sustained_decode_tokens_per_second": {"mean": 160.0},
            },
            "avx": {
                "prefill_ms": {"mean": 18.0},
                "decode_ms": {"mean": 80.0},
                "total_inference_ms": {"mean": 98.0},
                "sustained_decode_tokens_per_second": {"mean": 200.0},
            },
            "avx-packed": {
                "prefill_ms": {"mean": 15.0},
                "decode_ms": {"mean": 65.0},
                # Suppose packing took 50 ms -> total = 130 ms > 120 ms (no net benefit!)
                "total_inference_ms": {"mean": 130.0},
                "sustained_decode_tokens_per_second": {"mean": 246.15},
            },
        }
        cmp = mod.compute_relative_comparisons(summary)
        self.assertTrue(cmp["avx_vs_scalar"]["net_benefit_including_prep"])
        self.assertFalse(cmp["avx-packed_vs_scalar"]["net_benefit_including_prep"])
        self.assertFalse(cmp["avx_packed_vs_avx"]["net_benefit_including_prep"])
        self.assertGreater(cmp["avx-packed_vs_scalar"]["decode_speedup"], 1.0)
        self.assertLess(cmp["avx-packed_vs_scalar"]["total_inference_speedup_including_prep"], 1.0)

    def test_summarize_and_command_builders(self):
        stats = mod.summarize([10.0, 20.0, 30.0])
        self.assertEqual(stats["count"], 3)
        self.assertAlmostEqual(stats["mean"], 20.0)
        self.assertAlmostEqual(stats["median"], 20.0)
        self.assertAlmostEqual(stats["min"], 10.0)
        self.assertAlmostEqual(stats["max"], 30.0)
        with self.assertRaises(ValueError):
            mod.summarize([])
        with self.assertRaises(ValueError):
            mod.summarize([float("nan")])

        cmd = mod.build_bml_command("/bin/bml-model", "/m.gguf", "Hello", 16, 128, "avx-packed", 36864000)
        self.assertEqual(
            cmd,
            [
                "/bin/bml-model", "run", "--model", "/m.gguf", "--prompt", "Hello",
                "--predict", "16", "--context", "128",
                "--projection-backend", "avx", "--head-pack-bytes", "36864000",
            ],
        )
        self.assertEqual(
            mod.maybe_pin_command(cmd, 0, Path("/usr/bin/taskset"))[:3],
            ["/usr/bin/taskset", "-c", "0"],
        )
        self.assertEqual(mod.maybe_pin_command(cmd, 0, None), cmd)


if __name__ == "__main__":
    unittest.main()
