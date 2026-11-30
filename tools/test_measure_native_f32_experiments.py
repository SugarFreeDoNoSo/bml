import copy
import struct
import unittest

import measure_native_f32_experiments as exp


def fake_elf64_x86_64():
    return struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        3,
        62,
        1,
        0,
        0,
        0,
        0,
        64,
        0,
        0,
        0,
        0,
        0,
    )


def sample_nm_and_objdump(include_fma_in_exact=False, omit_fma_in_experimental=False):
    nm = "\n".join(
        [
            "0000000000001000 0000000000000020 t bml_kernels::native_f32::project_avx_rows::h0123456789abcdef",
            "0000000000002000 0000000000000020 t <bml_kernels::native_f32::PackedHead>::vector::h0123456789abcdef",
            "0000000000003000 0000000000000020 t bml_kernels::native_f32_fma_experimental::project_avx_fma_rows::h0123456789abcdef",
            "0000000000004000 0000000000000020 t bml_kernels::native_f32_fma_experimental::vector_packed_avx_fma::h0123456789abcdef",
        ]
    )
    exact_insn = "vfmadd231pd %ymm1,%ymm0,%ymm2" if include_fma_in_exact else "vaddpd %ymm1,%ymm2,%ymm2"
    fma_insn = "vaddpd %ymm1,%ymm2,%ymm2" if omit_fma_in_experimental else "vfmadd231pd %ymm1,%ymm0,%ymm2"
    objdump = "\n".join(
        [
            "0000000000001000 <bml_kernels::native_f32::project_avx_rows::h0123456789abcdef>:",
            "    1000: vmulpd %ymm1,%ymm0,%ymm1",
            f"    1004: {exact_insn}",
            "    1008: ret",
            "",
            "0000000000002000 <<bml_kernels::native_f32::PackedHead>::vector::h0123456789abcdef>:",
            "    2000: vcvtps2pd (%rax),%ymm0",
            "    2004: vmulpd %ymm1,%ymm0,%ymm1",
            "    2008: vaddpd %ymm1,%ymm2,%ymm2",
            "    200c: ret",
            "",
            "0000000000003000 <bml_kernels::native_f32_fma_experimental::project_avx_fma_rows::h0123456789abcdef>:",
            "    3000: vmovupd (%rax),%ymm0",
            f"    3004: {fma_insn}",
            "    3008: ret",
            "",
            "0000000000004000 <bml_kernels::native_f32_fma_experimental::vector_packed_avx_fma::h0123456789abcdef>:",
            "    4000: vcvtps2pd (%rax),%ymm0",
            f"    4004: {fma_insn}",
            "    4008: ret",
        ]
    )
    return nm, objdump


def valid_raw_report(avx=True, fma=True, packed_faster=True):
    backends = ["scalar"]
    if avx:
        backends.extend(["avx_row_major", "avx_packed"])
    if fma:
        backends.extend(["avx_fma_experimental", "avx_packed_fma_experimental"])

    shapes = [
        ("small_259x64", 259, 64, 200),
        ("medium_4096x288", 4096, 288, 10),
        ("stories15m_head_32000x288", 32000, 288, 2),
    ]
    workloads = []
    for name, rows, cols, iters in shapes:
        payload = rows * cols * 4
        prep_samples = []
        for rep in range(7):
            prep_samples.append(
                {
                    "ns": 1_000_000 + rep * 1000,
                    "payload_bytes": payload,
                    "reserved_bytes": payload,
                    "copied_weight_bytes": payload,
                    "allocation_calls": 1,
                    "requested_bytes": payload,
                    "peak_additional_live_bytes": payload,
                    "net_live_delta_bytes": payload,
                    "live_delta_after_drop_bytes": None if rep == 6 else 0,
                    "vm_rss_before_bytes": 10_000_000,
                    "vm_rss_while_live_bytes": 10_000_000 + payload,
                    "vm_hwm_before_bytes": 10_000_000,
                    "vm_hwm_while_live_bytes": 10_000_000 + payload,
                }
            )
        parity = {}
        exec_backends = []
        for b in backends:
            parity[b] = {
                "total_outputs": rows,
                "exact_bit_matches": rows,
                "finite_bit_divergences": 0,
                "non_finite_bit_divergences": 0,
                "is_bit_exact": True,
                "vector_groups": 0 if b == "scalar" else rows // 4,
                "scalar_rows": rows if b == "scalar" else rows % 4,
                "first_divergence": None,
            }
            if b == "scalar":
                per_eval = 500_000.0
            elif b == "avx_row_major":
                per_eval = 300_000.0
            elif b == "avx_packed":
                per_eval = 150_000.0 if packed_faster else 350_000.0
            elif b == "avx_fma_experimental":
                per_eval = 280_000.0
            else:
                per_eval = 140_000.0
            samples = [
                {
                    "rep": rep,
                    "order": "forward" if rep % 2 == 0 else "reverse",
                    "ns": int(per_eval * iters),
                    "per_eval_ns": per_eval,
                    "allocation_calls": 0,
                    "requested_bytes": 0,
                    "peak_additional_live_bytes": 0,
                    "checksum": 123456,
                }
                for rep in range(7)
            ]
            exec_backends.append({"backend": b, "samples": samples})
        workloads.append(
            {
                "name": name,
                "rows": rows,
                "cols": cols,
                "payload_bytes": payload,
                "eval_iters_per_sample": iters,
                "preparation_samples": prep_samples,
                "parity_vs_scalar": parity,
                "execution_backends": exec_backends,
            }
        )

    return {
        "arch": "x86_64" if avx else "aarch64",
        "os": "linux",
        "repetitions": 7,
        "avx_available": avx,
        "fma_available": fma,
        "fma_policy": exp.EXPECTED_POLICY,
        "allocator_positive_control_ok": True,
        "fma_divergence_control": {
            "separate_bits": 0,
            "fused_bits": 0xA880_0000,
            "report": {
                "total_outputs": 1,
                "exact_bit_matches": 0,
                "finite_bit_divergences": 1,
                "non_finite_bit_divergences": 0,
                "is_bit_exact": False,
                "vector_groups": 0,
                "scalar_rows": 1,
                "first_divergence": {
                    "row": 0,
                    "exact_bits": 0,
                    "fma_bits": 0xA880_0000,
                    "abs_diff_f64": 2.0 ** -46,
                },
            },
        },
        "lifecycle_contracts": {
            "budget_short_by_one": {
                "rejected": True,
                "payload_bytes": 66304,
                "allocation_calls": 1,
                "requested_bytes": 90,
                "peak_additional_live_bytes": 90,
                "net_live_delta_bytes": 0,
            },
            "shape_overflow": {
                "rejected": True,
                "allocation_calls": 1,
                "requested_bytes": 25,
                "peak_additional_live_bytes": 25,
                "net_live_delta_bytes": 0,
            },
            "pack_reuse_invalidation": {
                "payload_bytes": 66304,
                "reserved_bytes": 66304,
                "pack_allocation_calls": 1,
                "pack_requested_bytes": 66304,
                "pack_peak_additional_live_bytes": 66304,
                "pack_net_live_delta_bytes": 66304,
                "reuse_runs": 4 if avx else 0,
                "reuse_allocation_calls": 0,
                "reuse_requested_bytes": 0,
                "reuse_checksums_equal": True,
                "live_delta_after_drop_bytes": 0,
            },
        },
        "workloads": workloads,
    }


class NativeF32ExperimentTests(unittest.TestCase):
    def test_disassembly_verifies_exact_avx_isolation_and_experimental_fma_emission(self):
        nm, objdump = sample_nm_and_objdump()
        audit = exp.audit_experimental_binary(fake_elf64_x86_64(), nm, objdump)
        self.assertTrue(audit["exact_avx_isolated"])
        self.assertFalse(audit["exact_avx_fma_detected"])
        self.assertTrue(audit["experimental_fma_detected"])
        self.assertEqual(len(audit["exact_avx_symbols"]), 2)
        self.assertEqual(len(audit["experimental_fma_symbols"]), 2)

    def test_disassembly_rejects_fma_leak_into_exact_avx_and_missing_fma_in_experiment(self):
        nm, objdump = sample_nm_and_objdump(include_fma_in_exact=True)
        with self.assertRaises(ValueError):
            exp.audit_experimental_binary(fake_elf64_x86_64(), nm, objdump)

        nm2, objdump2 = sample_nm_and_objdump(omit_fma_in_experimental=True)
        with self.assertRaises(ValueError):
            exp.audit_experimental_binary(fake_elf64_x86_64(), nm2, objdump2)

    def test_validate_and_summarize_computes_crossover_and_preserves_no_net_benefit(self):
        summary = exp.validate_and_summarize(valid_raw_report(avx=True, fma=True, packed_faster=True))
        w0 = summary["workloads"][0]
        crossover = w0["packing_crossover"]
        self.assertTrue(crossover["k1_no_net_benefit"])
        self.assertEqual(crossover["break_even_evals"], 7)
        self.assertFalse(crossover["by_eval_count"][0]["net_benefit"])
        self.assertTrue(crossover["by_eval_count"][3]["net_benefit"])
        self.assertIsNotNone(w0["fma_vs_exact_avx"])

        # Scenario: Packing sin beneficio neto (packed slower than row-major).
        no_benefit = exp.validate_and_summarize(
            valid_raw_report(avx=True, fma=True, packed_faster=False)
        )
        nb_cross = no_benefit["workloads"][0]["packing_crossover"]
        self.assertIsNone(nb_cross["break_even_evals"])
        self.assertTrue(all(not row["net_benefit"] for row in nb_cross["by_eval_count"]))

    def test_non_avx_host_summary_validates_scalar_and_packing_contracts(self):
        summary = exp.validate_and_summarize(valid_raw_report(avx=False, fma=False))
        self.assertFalse(summary["avx_available"])
        self.assertFalse(summary["fma_available"])
        self.assertIsNone(summary["workloads"][0]["packing_crossover"])
        self.assertIsNone(summary["workloads"][0]["fma_vs_exact_avx"])

    def test_rejects_kernel_allocations_budget_leak_or_missing_fma_control(self):
        bad_alloc = copy.deepcopy(valid_raw_report())
        bad_alloc["workloads"][0]["execution_backends"][0]["samples"][0]["allocation_calls"] = 1
        with self.assertRaises(ValueError):
            exp.validate_and_summarize(bad_alloc)

        bad_budget = copy.deepcopy(valid_raw_report())
        bad_budget["lifecycle_contracts"]["budget_short_by_one"]["requested_bytes"] = 66304
        with self.assertRaises(ValueError):
            exp.validate_and_summarize(bad_budget)

        bad_ctrl = copy.deepcopy(valid_raw_report())
        bad_ctrl["fma_divergence_control"]["report"]["is_bit_exact"] = True
        with self.assertRaises(ValueError):
            exp.validate_and_summarize(bad_ctrl)

        bad_parity = copy.deepcopy(valid_raw_report())
        bad_parity["workloads"][0]["parity_vs_scalar"]["avx_packed"]["is_bit_exact"] = False
        with self.assertRaises(ValueError):
            exp.validate_and_summarize(bad_parity)


if __name__ == "__main__":
    unittest.main()
