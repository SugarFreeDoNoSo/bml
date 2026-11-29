"""Fixtures never execute fake ELF bytes; ordinary tests need no model or Docker."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import validate_fragment_elf as validator


SOURCE = "a" * 64


def fake_elf(machine=62):
    header = bytearray(64)
    header[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", header, 16, 3, machine, 1)
    struct.pack_into("<H", header, 52, 64)
    return bytes(header)


def bundle(root):
    (root / "run").mkdir()
    records = []
    for name in ["coordinator", "fragment_0", "fragment_1"]:
        path = root / "run" / name
        path.write_bytes(fake_elf() + name.encode())
        path.chmod(0o700)
        records.append({"file_name": name, "sha256": validator.sha256(path), "bytes": path.stat().st_size})
    fragments = []
    for index, record in enumerate(records[1:]):
        fragments.append({**record, "weight_bytes": 16,
                          "descriptor": {"version": 1, "source_sha256": SOURCE,
                                         "tensor_name": "output.weight", "row_start": index * 2,
                                         "row_end": (index + 1) * 2, "total_rows": 4, "cols": 2,
                                         "weights_sha256": "b" * 64}})
    report = {"format": "bml-native-head-fragments-v1", "target": "x86_64-unknown-linux-gnu",
              "cpu": "x86-64", "source_sha256": SOURCE, "normalized_source_sha256": SOURCE,
              "head_rows": 4, "head_cols": 2, "workers": 2, "fragments": fragments,
              "coordinator": records[0]}
    save_report(root, report)
    return report


def ffn_bundle(root):
    report = bundle(root)
    groups = []
    for layer in range(2):
        directory = f"ffn_down_{layer}"
        (root / "run" / directory).mkdir()
        records = []
        for index in range(2):
            name = f"fragment_{index}"
            path = root / "run" / directory / name
            path.write_bytes(fake_elf() + f"{directory}/{name}".encode())
            path.chmod(0o700)
            records.append({"file_name": name, "sha256": validator.sha256(path), "bytes": path.stat().st_size,
                            "weight_bytes": 12, "descriptor": {
                                "version": 1, "source_sha256": SOURCE, "tensor_name": f"blk.{layer}.ffn_down.weight",
                                "row_start": index, "row_end": index + 1, "total_rows": 2, "cols": 3,
                                "weights_sha256": "c" * 64}})
        groups.append({"layer": layer, "directory": directory, "rows": 2, "cols": 3, "fragments": records})
    report.update(format="bml-native-head-ffn-fragments-v1", scope="head-ffn-down",
                  block_count=2, feed_forward_length=3, ffn_down=groups,
                  aggregate_head_macs_per_projection=8, aggregate_macs_per_forward=20,
                  aggregate_fragment_weight_bytes=80)
    save_report(root, report)
    return report


def save_report(root, report):
    (root / "build-report.json").write_text(json.dumps(report))
    return validator.sha256(root / "build-report.json")


def outputs(name="case"):
    case = {"name": name, "tokens": [1, 3], "predict": 1, "context": 4}
    first = [0.5, -0.0, 1.0, -0.25]
    next_row = [0.25, 1.0, 0.0, -0.5]
    reference = {"prompt_tokens": [1, 3], "tokens": [2], "eos_id": 2,
                 "bytes": [], "text": "", "context": 4, "logits": [first, next_row]}
    all_bits = [[0, 0, 0, 0], [validator.float_bits(x) for x in first],
                [validator.float_bits(x) for x in next_row]]
    mono = {"mode": "monolithic", "run": deepcopy(reference), "all_logits_bits": all_bits,
            "forwarded_token_ids": [1, 3, 2], "source_sha256": SOURCE}
    fragmented = deepcopy(mono)
    fragmented["mode"] = "fragments"
    return case, reference, mono, fragmented


class IdentityTests(unittest.TestCase):
    def test_exact_amd64_bundle_and_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = bundle(root)
            report, identities = validator.verify_bundle(root, validator.sha256(root / "build-report.json"))
            self.assertEqual(report, expected)
            self.assertEqual(set(identities), {"coordinator", "fragment_0", "fragment_1"})

    def test_bad_hash_isa_symlink_or_size_never_reaches_execution(self):
        for mutation in ["hash", "isa", "symlink", "size"]:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                report = bundle(root)
                target = root / "run/fragment_0"
                if mutation == "hash":
                    report["fragments"][0]["sha256"] = "0" * 64
                elif mutation == "isa":
                    target.write_bytes(fake_elf(machine=183))
                    report["fragments"][0].update(sha256=validator.sha256(target), bytes=64)
                elif mutation == "symlink":
                    target.unlink()
                    target.symlink_to("fragment_1")
                else:
                    report["fragments"][0]["bytes"] += 1
                with patch.object(validator, "invoke") as execute, self.assertRaises(ValueError):
                    validator.verify_bundle(root, save_report(root, report))
                execute.assert_not_called()

    def test_incompatible_manifest_partitions_paths_sources_and_budgets(self):
        mutations = [
            lambda r: r.update(format="unknown"),
            lambda r: r.update(workers=3),
            lambda r: r.update(head_cols=4097),
            lambda r: r["fragments"][0].update(file_name="../fragment_0"),
            lambda r: r["fragments"][1]["descriptor"].update(row_start=1),
            lambda r: r["fragments"][1]["descriptor"].update(row_start=3),
            lambda r: r["fragments"][1]["descriptor"].update(row_end=3),
            lambda r: r["fragments"][0]["descriptor"].update(source_sha256="c" * 64),
            lambda r: r["fragments"][0]["descriptor"].update(version=True),
            lambda r: r["fragments"][1]["descriptor"].update(tensor_name="token_embd.weight"),
            lambda r: r["fragments"][0].update(weight_bytes=15),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                report = bundle(root)
                mutation(report)
                with self.assertRaises(ValueError):
                    validator.verify_bundle(root, save_report(root, report))

    def test_manifest_digest_and_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle(root)
            with self.assertRaisesRegex(ValueError, "JSON identity"):
                validator.verify_bundle(root, "0" * 64)
            path = root / "duplicate.json"
            path.write_text('{"x":1,"x":2}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                validator.read_json(path)


class FfnIdentityTests(unittest.TestCase):
    def test_every_layer_owns_exact_rows_and_distinct_nested_executables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = ffn_bundle(root)
            report, identities = validator.verify_bundle(root, validator.sha256(root / "build-report.json"))
            self.assertEqual(report, expected)
            self.assertEqual(set(identities), {"coordinator", "fragment_0", "fragment_1",
                                              "ffn_down_0/fragment_0", "ffn_down_0/fragment_1",
                                              "ffn_down_1/fragment_0", "ffn_down_1/fragment_1"})

    def test_layer_gaps_mixed_identity_paths_and_aggregate_counts_are_rejected(self):
        changes = [
            lambda r: r.update(scope="head"),
            lambda r: r.update(format="bml-native-head-fragments-v1"),
            lambda r: r.update(block_count=True),
            lambda r: r.update(block_count=1),
            lambda r: r["ffn_down"].pop(),
            lambda r: r["ffn_down"].reverse(),
            lambda r: r["ffn_down"][0].update(layer=True),
            lambda r: r["ffn_down"][0].update(directory="../ffn_down_0"),
            lambda r: r["ffn_down"][0].update(rows=1),
            lambda r: r["ffn_down"][0]["fragments"][0].update(file_name="../fragment_0"),
            lambda r: r["ffn_down"][0]["fragments"][0]["descriptor"].update(tensor_name="blk.1.ffn_down.weight"),
            lambda r: r["ffn_down"][0]["fragments"][0]["descriptor"].update(source_sha256="d" * 64),
            lambda r: r["ffn_down"][0]["fragments"][1]["descriptor"].update(row_start=0),
            lambda r: r["ffn_down"][1]["fragments"].pop(),
            lambda r: r.update(aggregate_macs_per_forward=19),
            lambda r: r.update(aggregate_fragment_weight_bytes=79),
            lambda r: r.update(aggregate_head_macs_per_projection=9),
        ]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                report = ffn_bundle(root)
                change(report)
                with self.assertRaises(ValueError):
                    validator.verify_bundle(root, save_report(root, report))

    def test_symlink_group_and_global_work_budget_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = ffn_bundle(root)
            group = root / "run/ffn_down_0"
            group.rename(root / "original-group")
            group.symlink_to(root / "original-group", target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "group directory"):
                validator.verify_bundle(root, save_report(root, report))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = ffn_bundle(root)
            report.update(head_cols=4096, feed_forward_length=4096)
            for fragment in report["fragments"]:
                fragment["descriptor"]["cols"] = 4096
                fragment["weight_bytes"] = 2 * 4096 * 4
            with self.assertRaisesRegex(ValueError, "aggregate fragment weight/work budget"):
                validator.verify_bundle(root, save_report(root, report))

    def test_actual_successful_call_counts_cover_every_forward_and_layer(self):
        _, _, mono, fragments = outputs()
        mono.update(head_calls=0, ffn_down_calls=[0, 0], head_worker_requests=0, ffn_down_worker_requests=[0, 0])
        fragments.update(head_calls=3, ffn_down_calls=[3, 3], head_worker_requests=6, ffn_down_worker_requests=[6, 6])
        values = {"monolithic": mono, "fragments": fragments}
        validator.validate_delegation_counts(values, 2, 3, 2)
        for key, value in [("head_calls", 0), ("head_worker_requests", 3),
                           ("ffn_down_worker_requests", [6, 3]), ("ffn_down_calls", [3]),
                           ("ffn_down_calls", [3, 0]), ("ffn_down_calls", [3, 4]),
                           ("ffn_down_calls", [True, 3])]:
            changed = deepcopy(values)
            changed["fragments"][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "delegation count"):
                validator.validate_delegation_counts(changed, 2, 3, 2)
        values["monolithic"]["ffn_down_calls"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "delegation count"):
            validator.validate_delegation_counts(values, 2, 3, 2)


class ParityTests(unittest.TestCase):
    def test_full_prefill_decode_bits_and_token_ids_match(self):
        case, reference, mono, fragmented = outputs()
        result = validator.compare_outputs(reference, mono, fragmented, case, 4)
        self.assertEqual(result["logits_compared"], 12)
        self.assertEqual(result["forward_positions"], 3)
        self.assertTrue(result["bit_identical"])

    def test_first_prefill_error_signed_zero_token_and_missing_position_are_caught(self):
        changes = [
            lambda x: x["all_logits_bits"][0].__setitem__(0, 1),
            lambda x: x["all_logits_bits"][1].__setitem__(1, 0),
            lambda x: x["run"].update(tokens=[1]),
            lambda x: x["all_logits_bits"].pop(0),
            lambda x: x["forwarded_token_ids"].reverse(),
            lambda x: x["all_logits_bits"][0].__setitem__(0, 0x7fc00000),
        ]
        for change in changes:
            case, reference, mono, fragmented = outputs()
            change(fragmented)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validator.compare_outputs(reference, mono, fragmented, case, 4)

    def test_canonical_reference_mismatch_is_not_hidden_by_agreeing_coordinators(self):
        case, reference, mono, fragmented = outputs()
        reference["logits"][0][0] = 0.75
        with self.assertRaisesRegex(ValueError, "canonical logits"):
            validator.compare_outputs(reference, mono, fragmented, case, 4)

    def test_case_budgets_and_disjoint_input_modes(self):
        first = outputs()[0]
        second = {**first, "name": "second"}
        self.assertEqual(len(validator.cases_from([first, second])), 2)
        for changed in [{**second, "context": 257}, {**second, "prompt": "Hi"},
                        {**second, "tokens": [True]}, {**second, "name": "../escape"}]:
            with self.subTest(case=changed), self.assertRaises(ValueError):
                validator.cases_from([first, changed])


class ExecutionTests(unittest.TestCase):
    def test_success_and_failure_controls_only_use_owned_staged_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = bundle(root)
            case, reference, mono, fragmented = outputs()
            second = {**case, "name": "other"}
            refs = root / "refs.json"
            refs.write_text(json.dumps({"format_version": 1, "source_sha256": SOURCE,
                                       "cases": [{"request": case, "result": reference},
                                                 {"request": second, "result": reference}]}))
            args = argparse.Namespace(bundle=root, build_report_sha256=validator.sha256(root / "build-report.json"),
                                      reference_json=refs, reference_sha256=validator.sha256(refs),
                                      output=root / "results", timeout=10)
            original_hash = validator.sha256(root / "run/fragment_0")
            def fake_invoke(command, cwd, timeout):
                if "--unknown-option" in command:
                    return 2, b"", b"unknown or repeated argument"
                if "257" in command:
                    return 2, b"", b"fragment context must be in 1..256"
                if Path(cwd).name == "missing-worker":
                    self.assertFalse((Path(cwd) / "fragment_0").exists())
                    return 2, b"", b"fragment executable missing or unreadable"
                if Path(cwd).name == "worker-hash":
                    return 2, b"", b"fragment executable SHA-256 mismatch"
                value = mono if "monolithic" in command else fragmented
                return 0, json.dumps(value).encode(), b""
            with patch.object(validator, "invoke", side_effect=fake_invoke) as execute:
                result = validator.validate(args)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(execute.call_count, 8)
            self.assertEqual(len(result["failure_checks"]), 4)
            self.assertFalse(result["distributed_evidence"])
            self.assertFalse(result["filesystem_isolation_verified"])
            self.assertEqual(validator.sha256(root / "run/fragment_0"), original_hash)

    def test_nested_staging_rejects_missing_or_changed_ffn_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ffn_bundle(root)
            case, reference, mono, fragmented = outputs()
            mono.update(head_calls=0, ffn_down_calls=[0, 0], head_worker_requests=0, ffn_down_worker_requests=[0, 0])
            fragmented.update(head_calls=3, ffn_down_calls=[3, 3], head_worker_requests=6, ffn_down_worker_requests=[6, 6])
            second = {**case, "name": "other"}
            refs = root / "refs.json"
            refs.write_text(json.dumps({"format_version": 1, "source_sha256": SOURCE,
                                       "cases": [{"request": case, "result": reference},
                                                 {"request": second, "result": reference}]}))
            args = argparse.Namespace(bundle=root, build_report_sha256=validator.sha256(root / "build-report.json"),
                                      reference_json=refs, reference_sha256=validator.sha256(refs),
                                      output=root / "results", timeout=10)
            original = validator.sha256(root / "run/ffn_down_1/fragment_0")

            def fake_invoke(command, cwd, timeout):
                cwd = Path(cwd)
                if "--unknown-option" in command:
                    return 1, b"", b"unknown option"
                if "257" in command:
                    return 1, b"", b"fragment context invalid"
                if cwd.name in ("missing-worker", "missing-ffn-worker"):
                    missing = "fragment_0" if cwd.name == "missing-worker" else "ffn_down_1/fragment_0"
                    self.assertFalse((cwd / missing).exists())
                    return 1, b"", b"fragment executable missing or unreadable"
                if cwd.name in ("worker-hash", "ffn-worker-hash"):
                    return 1, b"", b"fragment executable SHA-256 mismatch"
                self.assertTrue((cwd / "ffn_down_0/fragment_0").is_file())
                value = mono if "monolithic" in command else fragmented
                return 0, json.dumps(value).encode(), b""

            with patch.object(validator, "invoke", side_effect=fake_invoke) as execute:
                result = validator.validate(args)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(execute.call_count, 10)
            self.assertEqual(len(result["failure_checks"]), 6)
            self.assertEqual(result["cases"][0]["ffn_down_calls"], [3, 3])
            self.assertEqual(validator.sha256(root / "run/ffn_down_1/fragment_0"), original)

    def test_process_error_and_wrong_identity_never_become_success(self):
        for result in [(1, b"", b"worker error"), (0, b"{}", b"unexpected stderr")]:
            with self.subTest(result=result), self.assertRaises(ValueError):
                validator.success_json(result)


if __name__ == "__main__":
    unittest.main()
