"""Synthetic guards/staging tests; fake ELF bytes are never executed.

The mocked positive preparation path is NOT proof of acquiring/compiling the
real model. Actual CLI failure paths use the fixed, non-overridable identity.
"""

import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import prepare_ffn_pilot as pilot
import test_validate_fragment_elf as fixtures
import validate_fragment_elf as local


def arguments(root):
    model, compiler = root / "input.gguf", root / "bml-model"
    model.write_bytes(b"synthetic, not Stories15M")
    compiler.write_bytes(fixtures.fake_elf())
    compiler.chmod(0o700)
    return argparse.Namespace(action="compile", model=model, bml_model=compiler,
                              bml_model_sha256=local.sha256(compiler), output=root / "build-bundle",
                              runtime_output=root / "runtime", log_dir=root / "logs",
                              target=root / "target", workers=2, timeout=5)


@contextmanager
def synthetic_verified_model(path):
    """Mock only the real-model guard; retain a real descriptor for flow tests."""
    with Path(path).open("rb") as handle:
        yield handle.fileno(), pilot.fingerprint(os.fstat(handle.fileno()))


def synthetic_compiler(command, logs, fd, timeout):
    root = Path(command[command.index("--output") + 1])
    root.mkdir()
    report = fixtures.ffn_bundle(root)
    report.update(source_sha256=pilot.STORIES_SHA256, normalized_source_sha256=pilot.STORIES_SHA256,
                  source_bytes=pilot.STORIES_BYTES)
    for item in report["fragments"] + [item for group in report["ffn_down"] for item in group["fragments"]]:
        item["descriptor"]["source_sha256"] = pilot.STORIES_SHA256
    fixtures.save_report(root, report)
    # Files which must NEVER be staged, even if placed under an allowed build root.
    (root / "build").mkdir()
    (root / "build/model.bmlres").write_bytes(b"not runtime")
    (root / "run/unlisted.key").write_bytes(b"not a real key")
    (root / "raw.gguf").write_bytes(b"not a model")


class ModelIdentityTests(unittest.TestCase):
    def test_wrong_size_rejected_before_any_process_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory))
            with patch.object(pilot, "run_compiler") as execute, self.assertRaisesRegex(ValueError, "byte length"):
                pilot.prepare(args)
            execute.assert_not_called()
            for name in ("output", "runtime_output", "log_dir", "target"):
                self.assertFalse(getattr(args, name).exists())

    def test_exact_size_wrong_hash_rejected_before_any_process_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory))
            with args.model.open("wb") as handle:
                handle.truncate(pilot.STORIES_BYTES)  # Sparse, no giant allocation.
            with patch.object(pilot, "run_compiler") as execute, self.assertRaisesRegex(ValueError, "SHA-256"):
                pilot.prepare(args)
            execute.assert_not_called()
            self.assertFalse(args.log_dir.exists())
            self.assertFalse(args.output.exists())
            self.assertFalse(args.runtime_output.exists())

    def test_final_symlink_parent_symlink_and_fifo_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real = root / "real"
            real.mkdir()
            (real / "model").write_bytes(b"fixture")
            (root / "link").symlink_to(real, target_is_directory=True)
            (root / "model").symlink_to(real / "model")
            os.mkfifo(root / "fifo")
            for path in (root / "model", root / "link/model", root / "fifo"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    with pilot.verified_model(path):
                        self.fail("invalid model accepted")

    def test_hash_reads_are_bounded_and_success_is_mocked_identity_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sparse"
            with path.open("wb") as handle:
                handle.truncate(pilot.STORIES_BYTES)
            digest = MagicMock()
            digest.hexdigest.return_value = pilot.STORIES_SHA256
            with patch.object(pilot.hashlib, "sha256", return_value=digest), \
                    patch.object(pilot.os, "read", wraps=os.read) as reads:
                with pilot.verified_model(path) as (fd, identity):
                    self.assertEqual(identity[2], pilot.STORIES_BYTES)
                    self.assertGreater(fd, -1)
            self.assertGreater(reads.call_count, 2)
            self.assertTrue(all(call.args[1] <= 1024 * 1024 for call in reads.call_args_list))

    def test_changed_metadata_rejected_before_postcompile_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sparse"
            with path.open("wb") as handle:
                handle.truncate(pilot.STORIES_BYTES)
            with path.open("rb") as handle:
                identity = list(pilot.fingerprint(os.fstat(handle.fileno())))
                identity[-1] -= 1
                with patch.object(pilot.os, "read") as reads, self.assertRaisesRegex(ValueError, "changed"):
                    pilot.verify_fd(handle.fileno(), tuple(identity))
                reads.assert_not_called()

    def test_identity_cannot_be_overridden_on_user_entrypoint(self):
        with patch("sys.stderr", new_callable=io.StringIO):
            for option in ("--expected-sha256", "--model-sha256", "--expected-bytes"):
                with self.subTest(option=option), self.assertRaises(SystemExit):
                    pilot.parser().parse_args(["verify", "--model", "input", option, "anything"])

    def test_cli_wrong_model_reports_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory))
            with patch("sys.stderr", new_callable=io.StringIO) as stderr, patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(pilot.main(["verify", "--model", str(args.model)]), 1)
            self.assertIn("byte length", stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")


class PreparationFlowTests(unittest.TestCase):
    def test_mocked_compile_stages_only_verified_elfs_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory))
            seen = {}

            def compile_control(command, logs, fd, timeout):
                self.assertTrue(logs.is_dir())
                self.assertEqual(command[command.index("--model") + 1], f"/proc/self/fd/{fd}")
                self.assertEqual(command[-2:], ["--scope", "head-ffn-down"])
                # Replacing the path cannot substitute the held model descriptor.
                original = os.read(fd, 128)
                args.model.rename(args.model.with_suffix(".old"))
                args.model.write_bytes(b"replacement")
                os.lseek(fd, 0, os.SEEK_SET)
                self.assertEqual(os.read(fd, 128), original)
                seen["held_fd"] = True
                synthetic_compiler(command, logs, fd, timeout)

            with patch.object(pilot, "verified_model", synthetic_verified_model), \
                    patch.object(pilot, "verify_fd") as postcheck, \
                    patch.object(pilot, "run_compiler", side_effect=compile_control):
                receipt = pilot.prepare(args)
            postcheck.assert_called_once()
            self.assertTrue(seen["held_fd"])
            self.assertEqual(receipt["execution"], "not-run")
            self.assertEqual(receipt["source_sha256"], pilot.STORIES_SHA256)
            self.assertFalse(receipt["runtime_external_gguf"])
            self.assertFalse(receipt["runtime_identity_keys"])
            self.assertEqual(len(receipt["runtime_elfs"]), 7)
            files = {str(p.relative_to(args.runtime_output)) for p in args.runtime_output.rglob("*") if p.is_file()}
            self.assertEqual(files, {"build-report.json"} | {f"run/{name}" for name in receipt["runtime_elfs"]})
            self.assertTrue((args.output / "build/model.bmlres").is_file())
            self.assertTrue((args.log_dir / "preparation.json").is_file())

    def test_compiler_wrong_identity_or_existing_destination_never_spawns(self):
        for fault in ("compiler", "destination", "overlap"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                args = arguments(Path(directory))
                if fault == "compiler":
                    args.bml_model_sha256 = "0" * 64
                elif fault == "destination":
                    args.runtime_output.mkdir()
                else:
                    args.runtime_output = args.output / "runtime"
                with patch.object(pilot, "verified_model", synthetic_verified_model), \
                        patch.object(pilot, "run_compiler") as execute, self.assertRaises(ValueError):
                    pilot.prepare(args)
                execute.assert_not_called()
                self.assertFalse(args.log_dir.exists())

    def test_postcompile_mutation_or_wrong_source_prevents_runtime_staging(self):
        for fault in ("changed", "bytes", "source", "workers", "scope"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                args = arguments(Path(directory))

                def compile_control(*values):
                    synthetic_compiler(*values)
                    report = json.loads((args.output / "build-report.json").read_text())
                    if fault == "bytes":
                        report["source_bytes"] += 1
                    elif fault == "source":
                        report["source_sha256"] = "b" * 64
                    elif fault == "workers":
                        report["workers"] += 1
                    elif fault == "scope":
                        report["scope"] = "head"
                    fixtures.save_report(args.output, report)

                with patch.object(pilot, "verified_model", synthetic_verified_model), \
                        patch.object(pilot, "verify_fd", side_effect=ValueError("changed") if fault == "changed" else None), \
                        patch.object(pilot, "run_compiler", side_effect=compile_control), self.assertRaises(ValueError):
                    pilot.prepare(args)
                self.assertFalse(args.runtime_output.exists())
                self.assertTrue(args.output.exists())
                self.assertTrue(args.log_dir.exists())
                self.assertFalse((args.log_dir / "preparation.json").exists())

    def test_failed_compiler_preserves_diagnostics_without_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            args = arguments(Path(directory))

            def failure(command, logs, fd, timeout):
                (logs / "failure.txt").write_text("synthetic compiler failure")
                raise ValueError("compiler failed")

            with patch.object(pilot, "verified_model", synthetic_verified_model), \
                    patch.object(pilot, "run_compiler", side_effect=failure), self.assertRaises(ValueError):
                pilot.prepare(args)
            self.assertTrue((args.log_dir / "failure.txt").exists())
            self.assertFalse(args.runtime_output.exists())

    def test_timeout_kills_only_new_child_group_and_passes_model_fd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = MagicMock(pid=2345)
            process.wait.side_effect = [subprocess.TimeoutExpired(["compiler"], 1), 0]
            with patch.object(pilot.subprocess, "Popen", return_value=process) as spawn, \
                    patch.object(pilot.os, "killpg") as kill, self.assertRaisesRegex(ValueError, "deadline"):
                pilot.run_compiler(["compiler"], root, 42, 1)
            self.assertEqual(spawn.call_args.kwargs["pass_fds"], (42,))
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            kill.assert_called_once_with(2345, signal.SIGKILL)
            self.assertTrue((root / "compiler.stderr").exists())

    def test_staging_copy_tampering_fails_identity_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            fixtures.ffn_bundle(bundle)
            report_hash = local.sha256(bundle / "build-report.json")
            _, identities = local.verify_bundle(bundle, report_hash)
            real_copy = pilot.shutil.copyfile

            def tamper(source, destination):
                result = real_copy(source, destination)
                if Path(destination).name == "fragment_0":
                    with Path(destination).open("ab") as handle:
                        handle.write(b"tampered")
                return result

            with patch.object(pilot.shutil, "copyfile", side_effect=tamper), self.assertRaises(ValueError):
                pilot.stage_runtime(bundle, root / "runtime", report_hash, identities)


class PilotOciStaticTests(unittest.TestCase):
    def test_pinned_source_only_nonroot_recipe_and_closed_context(self):
        root = Path(__file__).resolve().parents[1]
        dockerfile = root / "docker/elf-fragments/Pilot.Dockerfile"
        text = dockerfile.read_text()
        expected = {"tools/validate_fragment_elf.py", "tools/validate_fragment_tcp.py",
                    "tools/fragment_private_transport.py", "tools/validate_fragment_private.py",
                    "tools/validate_ffn_fragment_private.py"}
        copies = [line.split() for line in text.splitlines() if line.startswith("COPY ")]
        self.assertEqual({parts[2] for parts in copies}, expected)
        self.assertTrue(all(parts[1] == "--chmod=0444" for parts in copies))
        self.assertIn("USER 1000:1000", text)
        self.assertIn("python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c", text)
        self.assertFalse(any(line.startswith(("RUN ", "ADD ", "EXPOSE ")) for line in text.splitlines()))
        rules = [line for line in dockerfile.with_name(dockerfile.name + ".dockerignore").read_text().splitlines()
                 if line and not line.startswith("#")]
        self.assertEqual(rules[0], "**")
        admitted_files = {rule[1:] for rule in rules if rule.startswith("!") and not rule.endswith("/")}
        self.assertEqual(admitted_files, expected | {"docker/elf-fragments/Pilot.Dockerfile",
                                                   "docker/elf-fragments/Pilot.Dockerfile.dockerignore"})
        self.assertTrue(all("*" not in name for name in admitted_files))
        for unwanted in ("stories15M.gguf", "tools/model.gguf", "tools/issuer.key", "tools/runtime.pem",
                         "tools/cert.crt", "crates/a/key.key", "tests/private/credentials.json", "target/coordinator"):
            self.assertNotIn(unwanted, admitted_files)
        for source in expected:
            self.assertTrue((root / source).is_file())


if __name__ == "__main__":
    unittest.main()
