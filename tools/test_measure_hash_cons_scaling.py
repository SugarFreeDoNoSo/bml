"""Unit tests for tools/measure_hash_cons_scaling.py."""
from __future__ import annotations

import copy
import math
import unittest

import measure_hash_cons_scaling as mod


def synthetic_rows(
    square_hc_exp: float = 0.5,
    binary_hc_log: bool = True,
    const_pool_len: int = 0,
) -> list[dict]:
    rows: list[dict] = []
    for family, params in mod.EXPECTED_FAMILIES.items():
        for param in params:
            n = mod.expected_logical_bml_ops(family, param)
            for variant in mod.EXPECTED_VARIANTS:
                unique = mod.expected_unique_bml_nodes(family, param, variant)
                if variant == "rpn_hash_cons":
                    if family == "square_repeated_chain":
                        base_ns = 12.0 * (n**square_hc_exp)
                    elif binary_hc_log:
                        base_ns = 18.0 * math.log2(n + 1.0)
                    else:
                        base_ns = 10.0 * n
                elif variant == "rpn_unshared":
                    base_ns = 14.0 * n
                else:
                    base_ns = 9.0 * n
                samples = [base_ns * (1.0 + 0.002 * (i - 5)) for i in range(mod.EXPECTED_SAMPLES)]
                rows.append(
                    {
                        "family": family,
                        "parameter": param,
                        "logical_bml_ops": n,
                        "variant": variant,
                        "unique_bml_nodes": unique,
                        "total_dag_nodes": unique + 2,
                        "rpn_ops": 0 if variant == "direct_unshared" else unique * 2 + 1,
                        "const_pool_len": const_pool_len,
                        "build_ns": 100 * n if variant != "direct_unshared" else 0,
                        "evals_per_sample": 100,
                        "oracle_x1_bits": 0x3FF0_0000_0000_0000,
                        "oracle_x2_bits": 0x4000_0000_0000_0000,
                        "sample_ns_per_eval": samples,
                    }
                )
    return rows


class MeasureHashConsScalingTest(unittest.TestCase):
    def test_fit_power_law_recovers_exact_exponent(self) -> None:
        pts = [(float(n), 3.5 * (n**0.5)) for n in (16, 64, 256, 1024, 4096)]
        fit = mod.fit_power_law(pts)
        self.assertAlmostEqual(fit["exponent_k"], 0.5, places=10)
        self.assertAlmostEqual(fit["prefactor_c"], 3.5, places=10)
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=10)
        self.assertAlmostEqual(fit["ci95_low"], 0.5, places=10)
        self.assertAlmostEqual(fit["ci95_high"], 0.5, places=10)

    def test_validate_accepts_sublinear_hash_cons_with_linear_controls(self) -> None:
        summary = mod.validate_and_summarize(synthetic_rows())
        self.assertEqual(len(summary["cases"]), 36)
        self.assertTrue(all(c["passed"] for c in summary["acceptance_checks"]))
        sq_k = summary["fits"]["square_repeated_chain"]["rpn_hash_cons"][
            "runtime_asymptotic_n_ge_100"
        ]["exponent_k"]
        bin_k = summary["fits"]["binary_repeated_tree"]["rpn_hash_cons"][
            "runtime_asymptotic_n_ge_100"
        ]["exponent_k"]
        self.assertAlmostEqual(sq_k, 0.5, places=3)
        self.assertLess(bin_k, 0.25)

    def test_validate_rejects_linear_hash_cons_regression(self) -> None:
        rows = synthetic_rows(square_hc_exp=0.98)
        with self.assertRaisesRegex(ValueError, "Sublinear scaling acceptance check failed"):
            mod.validate_and_summarize(rows)

    def test_validate_rejects_constant_folding(self) -> None:
        rows = synthetic_rows(const_pool_len=1)
        with self.assertRaisesRegex(ValueError, "Constant folding detected"):
            mod.validate_and_summarize(rows)

    def test_validate_rejects_constant_oracle(self) -> None:
        rows = synthetic_rows()
        for row in rows:
            if row["family"] == "square_repeated_chain" and row["parameter"] == 4:
                row["oracle_x2_bits"] = row["oracle_x1_bits"]
        with self.assertRaisesRegex(ValueError, "Non-dynamic constant oracle"):
            mod.validate_and_summarize(rows)

    def test_validate_rejects_oracle_mismatch_between_variants(self) -> None:
        rows = copy.deepcopy(synthetic_rows())
        for row in rows:
            if (
                row["family"] == "binary_repeated_tree"
                and row["parameter"] == 6
                and row["variant"] == "rpn_hash_cons"
            ):
                row["oracle_x1_bits"] = 0x4008_0000_0000_0000
        with self.assertRaisesRegex(ValueError, "Oracle mismatch"):
            mod.validate_and_summarize(rows)

    def test_validate_rejects_missing_case(self) -> None:
        rows = synthetic_rows()[:-1]
        with self.assertRaisesRegex(ValueError, "Case set mismatch"):
            mod.validate_and_summarize(rows)


if __name__ == "__main__":
    unittest.main()
