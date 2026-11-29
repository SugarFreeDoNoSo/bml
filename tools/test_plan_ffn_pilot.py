"""Pure offline planning with synthetic metadata/certificates, never SSL or ELF execution."""

import argparse
import io
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import plan_ffn_pilot as planner
import test_validate_ffn_fragment_private as fixture
import validate_fragment_elf as local


def inputs(root):
    bundle = root / "bundle"
    fixture.fixture_bundle(bundle, blocks=6, workers=2)
    credentials = root / "credentials"
    pins = []
    for layer in (1, 4):
        directory = credentials / f"ffn_down_{layer}"
        fixture.credentials(directory, layer)
        pins.append(f"{layer}:{local.sha256(directory / 'manifest.json')}")
    return argparse.Namespace(bundle=bundle, credentials=credentials,
        build_report_sha256=local.sha256(bundle / "build-report.json"),
        remote_layers="1,4", credential_manifest_sha256=pins,
        driver_ip="10.1.2.3", worker_ip="10.2.3.4", worker_port_base=44761, proxy_port_base=45761,
        topology="two-tasks", synthetic_fixture=True)


class OfflinePlanTests(unittest.TestCase):
    def test_six_blocks_exact_ports_bindings_rounds_and_no_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            args = inputs(Path(directory))
            with patch.object(socket, "socket", side_effect=AssertionError("network forbidden")), \
                    patch.object(subprocess, "Popen", side_effect=AssertionError("execution forbidden")):
                result = planner.make_plan(args)
                again = planner.make_plan(args)
            self.assertEqual(result, again)
            self.assertEqual(result["execution"], "not-run")
            self.assertEqual(result["model_evidence"], "synthetic-fixture-only")
            self.assertEqual(result["local_layers"], [0, 2, 3, 5])
            self.assertEqual(result["remote_layers"], [1, 4])
            self.assertEqual(result["projection_round_count"], 7)
            self.assertEqual(result["remote_projection_round_count"], 2)
            self.assertEqual(result["projection_worker_requests_per_forward_position"], 14)
            self.assertEqual(result["remote_worker_requests_per_forward_position"], 4)
            self.assertEqual(result["peak_elf_worker_bound"], 6)
            self.assertEqual([item["worker_config"]["port"] for item in result["listeners"]], list(range(44761, 44765)))
            self.assertEqual([item["client_config"]["listen_port"] for item in result["listeners"]], list(range(45761, 45765)))
            self.assertEqual(len(result["driver_runtime_elfs"]), 11)
            self.assertEqual(len(result["remote_runtime_elfs"]), 4)
            self.assertFalse(set(result["driver_runtime_elfs"]) & set(result["remote_runtime_elfs"]))
            self.assertFalse(result["distinct_hosts_verified"])
            self.assertFalse(result["distinct_az_verified"])
            self.assertTrue(result["distinct_az_required_before_distributed_acceptance"])
            for item in result["listeners"]:
                self.assertEqual(item["worker_config"]["descriptor"], item["client_config"]["descriptor"])
                self.assertEqual(item["worker_config"]["tls"]["peer_cert_sha256"], item["driver_certificate_sha256"])
                self.assertEqual(item["client_config"]["tls"]["peer_cert_sha256"], item["worker_certificate_sha256"])
                self.assertEqual(item["worker_config"]["allowed_peer_ips"], [args.driver_ip])
                self.assertFalse(item["worker_config"]["bootstrap_peer_from_certificate"])
                self.assertEqual(item["worker_config"]["elf_sha256"], item["elf_identity"]["sha256"])
                self.assertIn(item["credential_manifest_sha256"], args.credential_manifest_sha256[item["layer"] == 4])
            text = json.dumps(result)
            self.assertNotIn("BEGIN PRIVATE", text)
            self.assertNotIn("unit dummy", text)
            self.assertNotIn("issuer/", text)

    def test_single_task_has_same_private_ip_and_remains_one_host_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            args = inputs(Path(directory))
            args.topology = "single-task"
            args.worker_ip = args.driver_ip
            result = planner.make_plan(args)
            self.assertEqual(result["driver_task"], result["worker_task"])
            self.assertFalse(result["distinct_az_required_before_distributed_acceptance"])
            self.assertFalse(result["distinct_hosts_verified"])

    def test_public_wildcard_duplicate_overflow_overlap_and_wrong_model_rejected(self):
        changes = [dict(worker_ip="0.0.0.0"), dict(driver_ip="8.8.8.8"), dict(worker_ip="127.0.0.1"),
                   dict(worker_ip="10.1.2.3"), dict(topology="single-task"), dict(worker_port_base=65534),
                   dict(proxy_port_base=44762), dict(worker_port_base=0), dict(synthetic_fixture=False),
                   dict(remote_layers="1,1"), dict(remote_layers="1,4,5,0"), dict(remote_layers="6")]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                args = inputs(Path(directory))
                vars(args).update(change)
                with self.assertRaises((ValueError, planner.transport.TransportError)):
                    planner.make_plan(args)

    def test_report_elf_and_credential_identity_mixups_rejected(self):
        for fault in ("report", "elf", "pin", "pin-missing", "pin-duplicate", "credential"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                args = inputs(Path(directory))
                if fault == "report":
                    args.build_report_sha256 = "f" * 64
                elif fault == "elf":
                    with (args.bundle / "run/ffn_down_1/fragment_0").open("ab") as handle:
                        handle.write(b"tamper")
                elif fault == "pin":
                    args.credential_manifest_sha256[0] = "1:" + "0" * 64
                elif fault == "pin-missing":
                    args.credential_manifest_sha256.pop()
                elif fault == "pin-duplicate":
                    args.credential_manifest_sha256.append(args.credential_manifest_sha256[0])
                else:
                    (args.credentials / "ffn_down_1/runtime/worker-0/cert.crt").write_text("invalid")
                with self.assertRaises(ValueError):
                    planner.make_plan(args)

    def test_user_entrypoint_emits_plan_only(self):
        with tempfile.TemporaryDirectory() as directory:
            args = inputs(Path(directory))
            command = ["--bundle", str(args.bundle), "--credentials", str(args.credentials),
                       "--build-report-sha256", args.build_report_sha256,
                       "--driver-ip", args.driver_ip, "--worker-ip", args.worker_ip,
                       "--remote-layers", "1,4", "--synthetic-fixture"]
            for pin in args.credential_manifest_sha256:
                command.extend(["--credential-manifest-sha256", pin])
            with patch("sys.stdout", new_callable=io.StringIO) as stdout:
                self.assertEqual(planner.main(command), 0)
            self.assertEqual(json.loads(stdout.getvalue())["projection_round_count"], 7)


if __name__ == "__main__":
    unittest.main()
