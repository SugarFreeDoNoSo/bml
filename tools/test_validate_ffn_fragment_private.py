"""No real sockets, TLS handshakes, generated ELF execution or credentials here."""

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import ssl
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from test_validate_fragment_elf import SOURCE, fake_elf, outputs
import validate_ffn_fragment_private as ffn
import validate_fragment_elf as local
import validate_fragment_private as private


WORKER_IP = "172.31.3.94"
DRIVER_IP = "172.26.91.250"


def fixture_bundle(root, blocks=6, workers=2):
    """Metadata control only: dummy ELF headers are never executed."""
    run = root / "run"
    run.mkdir(parents=True)
    rows, width, ffn_width = max(4, workers), max(2, workers), 3

    def executable(directory, name):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_bytes(fake_elf() + str(path.relative_to(run)).encode())
        path.chmod(0o700)
        return {"file_name": name, "sha256": local.sha256(path), "bytes": path.stat().st_size}

    def group(directory, group_rows, cols, tensor):
        fragments = []
        for index in range(workers):
            start, end = index * group_rows // workers, (index + 1) * group_rows // workers
            fragments.append({**executable(directory, f"fragment_{index}"),
                "weight_bytes": (end - start) * cols * 4,
                "descriptor": {"version": 1, "source_sha256": SOURCE, "tensor_name": tensor,
                               "row_start": start, "row_end": end, "total_rows": group_rows,
                               "cols": cols, "weights_sha256": "b" * 64}})
        return fragments

    report = {"format": "bml-native-head-ffn-fragments-v1", "scope": "head-ffn-down",
              "target": "x86_64-unknown-linux-gnu", "cpu": "x86-64",
              "source_sha256": SOURCE, "normalized_source_sha256": SOURCE,
              "head_rows": rows, "head_cols": width, "workers": workers,
              "coordinator": executable(run, "coordinator"),
              "fragments": group(run, rows, width, "output.weight"),
              "block_count": blocks, "feed_forward_length": ffn_width,
              "ffn_down": []}
    for layer in range(blocks):
        directory = f"ffn_down_{layer}"
        report["ffn_down"].append({"layer": layer, "directory": directory, "rows": width,
            "cols": ffn_width, "fragments": group(run / directory, width, ffn_width,
                                                   f"blk.{layer}.ffn_down.weight")})
    macs = rows * width + blocks * width * ffn_width
    report.update(aggregate_macs_per_forward=macs, aggregate_fragment_weight_bytes=4 * macs,
                  aggregate_head_macs_per_projection=rows * width)
    (root / "build-report.json").write_text(json.dumps(report))
    return report


def credentials(root, layer, workers=2):
    root.mkdir(mode=0o700, parents=True)
    run_id = f"{layer + 1:032x}"
    ca = f"unit-only CA {layer}".encode()
    manifest = {"format": "bml-fragment-run-credentials-v1", "run_id": run_id,
                "openssl_version": "unit-only, never loaded in SSL",
                "ca_certificate_sha256": hashlib.sha256(ca).hexdigest(), "roles": {}}
    for role in private.role_names(workers):
        directory = root / "runtime" / role
        directory.mkdir(mode=0o700, parents=True)
        certificate = f"unit-only certificate {layer} {role}".encode()
        for name, data in (("ca.crt", ssl.DER_cert_to_PEM_cert(ca).encode()),
                           ("cert.crt", ssl.DER_cert_to_PEM_cert(certificate).encode()),
                           ("key.key", b"unit dummy, never loaded by SSL")):
            path = directory / name
            path.write_bytes(data)
            path.chmod(0o600)
        manifest["roles"][role] = {
            "certificate_sha256": hashlib.sha256(certificate).hexdigest(),
            "server_name": f"{role}.{run_id}.bml.invalid",
            "files": {key: f"runtime/{role}/{name}" for key, name in private.TLS_NAMES.items()}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "issuer").mkdir(mode=0o700)
    (root / "issuer" / "ca.key").write_text("unit issuer must never be copied")
    return manifest


def result(remote_layers, blocks=6, workers=2):
    case, reference, mono, actual = outputs()
    positions = len(mono["all_logits_bits"])
    for value, count in ((mono, 0), (actual, positions)):
        value.update(head_calls=count, head_worker_requests=count * workers,
                     ffn_down_calls=[count] * blocks, ffn_down_worker_requests=[count * workers] * blocks)
    actual.update(mode="ffn-tcp-test" if remote_layers else "fragments",
                  ffn_down_routes=["loopback-proxy" if i in remote_layers else "local" for i in range(blocks)],
                  ffn_down_remote_calls=[positions if i in remote_layers else 0 for i in range(blocks)],
                  ffn_down_local_calls=[0 if i in remote_layers else positions for i in range(blocks)])
    return case, reference, mono, actual


def prepare(root, blocks=6, workers=2, remote=(1, 4)):
    bundle = root / "bundle"
    report = fixture_bundle(bundle, blocks, workers)
    credential_root = root / "credentials"
    for layer in remote:
        credentials(credential_root / f"ffn_down_{layer}", layer, workers)
    case, reference, mono, actual = result(remote, blocks, workers)
    refs = root / "reference.json"
    refs.write_text(json.dumps({"format_version": 1, "source_sha256": SOURCE,
                               "cases": [{"request": case, "result": reference},
                                         {"request": {**case, "name": "second"}, "result": reference}]}))
    args = argparse.Namespace(bundle=bundle, build_report_sha256=local.sha256(bundle / "build-report.json"),
                              reference_json=refs, reference_sha256=local.sha256(refs),
                              credentials_root=credential_root, worker_ip=WORKER_IP, driver_ip=DRIVER_IP,
                              output=root / "validation", timeout=240, remote_layers=",".join(map(str, remote)),
                              trusted_generated_artifacts=True, test_ephemeral_ports=True)
    return args, report, mono, actual


class SelectionTests(unittest.TestCase):
    def test_explicit_indices_default_and_elf_process_budget(self):
        self.assertEqual(ffn.select_remote_layers("4,1", 6, 2), (1, 4))
        self.assertEqual(ffn.select_remote_layers(None, 6, 2), (5,))
        self.assertEqual(ffn.select_remote_layers(None, 2, 2), (1,))
        self.assertEqual(ffn.select_remote_layers("0,1,2", 6, 2), (0, 1, 2))  # 8 ELF workers
        self.assertEqual(ffn.select_remote_layers("0", 6, 4), (0,))
        for text, workers in (("0,1,2,3", 2), ("1,4", 3), ("0", 5), ("", 2),
                              ("1,1", 2), ("6", 2), ("-1", 2), ("01", 2),
                              ("1, 4", 2), ("1,", 2), ("１", 2), ("1" * 129, 2)):
            with self.subTest(text=text, workers=workers), self.assertRaises(ValueError):
                ffn.select_remote_layers(text, 6, workers)
        with self.assertRaises(ValueError):
            ffn.validate_remote_layers((True,), 6, 2)


class CredentialsAndStaging(unittest.TestCase):
    def test_manifest_layers_workers_and_only_selected_credentials_are_staged(self):
        for blocks, workers, remote in ((6, 2, (1, 4)), (6, 3, (4,)), (1, 1, (0,)), (2, 2, (1,))):
            with self.subTest(blocks=blocks, workers=workers), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args, report, _, _ = prepare(root, blocks, workers, remote)
                creds = ffn.verify_group_credentials(args.credentials_root, remote, workers)
                self.assertEqual(set(creds), set(remote))
                _, identities = local.verify_bundle(args.bundle, args.build_report_sha256)
                for name, selected in (("local", ()), ("mixed", remote)):
                    driver, groups = ffn.stage_plan(args.bundle, root / name, report, identities, creds, selected)
                    self.assertTrue((driver / "coordinator").is_file())
                    for layer in range(blocks):
                        self.assertEqual((driver / f"ffn_down_{layer}").exists(), layer not in selected)
                        view, ids = ffn.group_view(report, identities, layer)
                        self.assertEqual(len(view["fragments"]), workers)
                        self.assertEqual(set(ids), {f"fragment_{i}" for i in range(workers)})
                    for layer, roles in groups.items():
                        self.assertEqual(set(roles), set(private.role_names(workers)))
                        self.assertEqual({p.name for p in roles["driver"].iterdir()}, {"tls"})
                        for index in range(workers):
                            worker = roles[f"worker-{index}"]
                            self.assertEqual({p.name for p in worker.iterdir()}, {"tls", f"fragment_{index}"})
                            self.assertEqual(local.sha256(worker / f"fragment_{index}"),
                                             identities[f"ffn_down_{layer}/fragment_{index}"]["sha256"])
                        for role, path in roles.items():
                            self.assertEqual((path / "tls/key.key").stat().st_mode & 0o777, 0o600)
                            self.assertEqual(private.certificate_digest(path / "tls/cert.crt"),
                                             creds[layer][0]["roles"][role]["certificate_sha256"])
                    self.assertFalse(any(p.name == "issuer" for p in (root / name).rglob("*")))
                with self.assertRaisesRegex(ValueError, "missing remote group credentials"):
                    ffn.stage_plan(args.bundle, root / "bad", report, identities, {}, remote)
                self.assertFalse((root / "bad").exists())

    def test_reused_group_run_or_issuer_rejects(self):
        for field in ("run_id", "ca_certificate_sha256", "certificate_sha256"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                args, _, _, _ = prepare(Path(directory))
                records = [private.verify_credentials(args.credentials_root / f"ffn_down_{i}") for i in (1, 4)]
                if field == "certificate_sha256":
                    records[1][0]["roles"]["driver"][field] = records[0][0]["roles"]["driver"][field]
                else:
                    records[1][0][field] = records[0][0][field]
                with patch.object(private, "verify_credentials", side_effect=records), self.assertRaises(ValueError):
                    ffn.verify_group_credentials(args.credentials_root, (1, 4), 2)


class ParityTests(unittest.TestCase):
    def test_every_layer_prefill_decode_bits_and_route_counts_are_bound(self):
        for remote in ((), (1, 4)):
            case, reference, mono, actual = result(remote)
            before = deepcopy(actual)
            report = {"format": "bml-native-head-ffn-fragments-v1", "source_sha256": SOURCE,
                      "head_rows": 4, "block_count": 6, "workers": 2}
            compared = ffn.checked_parity(reference, mono, actual, case, report, remote)
            self.assertEqual(compared["logits_compared"], 12)
            self.assertTrue(compared["bit_identical"])
            self.assertEqual(actual, before)
            mutations = [lambda x: x["all_logits_bits"][0].__setitem__(0, 1),
                         lambda x: x.__setitem__("source_sha256", "0" * 64),
                         lambda x: x.__setitem__("mode", "monolithic")]
            for layer in range(6):
                for key in ("ffn_down_calls", "ffn_down_worker_requests", "ffn_down_remote_calls", "ffn_down_local_calls"):
                    mutations.append(lambda x, key=key, layer=layer: x[key].__setitem__(layer, -1))
                mutations.append(lambda x, layer=layer: x["ffn_down_routes"].__setitem__(layer, "wrong"))
            for mutate in mutations:
                bad = deepcopy(actual)
                mutate(bad)
                with self.assertRaises(ValueError):
                    ffn.checked_parity(reference, mono, bad, case, report, remote)


class OrchestrationTests(unittest.TestCase):
    def test_six_layers_local_and_mixed_two_cases_finish_every_role_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            args, report, mono, _ = prepare(Path(directory))
            created, selected_layers, modes = [], [], []
            class Owned:
                def __init__(self, ready):
                    self.ready, self.closed = ready, False
                def close(self, success, _deadline, _credentials, _driver):
                    self.closed, self.success = True, success
                    return {"cleanup_confirmed": True, "exit_code": 0 if success else -9}
            def start(command, cwd, label, deadline, parse, processes, bootstrap=False):
                self.assertFalse(bootstrap)
                config = local.read_json(command[command.index("--config") + 1])
                role = command[2]
                layer = int(re.search(r"-layer-(\d+)-", label)[1])
                selected_layers.append(layer)
                self.assertEqual(config["descriptor"]["tensor_name"], f"blk.{layer}.ffn_down.weight")
                self.assertEqual(config["descriptor"]["cols"], report["feed_forward_length"])
                if role == "worker":
                    self.assertEqual(config["allowed_peer_ips"], [DRIVER_IP])
                    self.assertFalse(config["bootstrap_peer_from_certificate"])
                raw = (json.dumps({"format": f"bml-private-fragment-{role}-v1",
                                   "address": f"{WORKER_IP if role == 'worker' else '127.0.0.1'}:{32000 + len(created)}",
                                   "run_id": config["run_id"]}) + "\n").encode()
                process = Owned(parse(raw))
                processes.append(process)
                created.append(process)
                return process
            def invoke(command, cwd, timeout):
                self.assertLessEqual(timeout, 30)
                mode = command[command.index("--mode") + 1]
                modes.append(mode)
                if mode == "monolithic":
                    actual = mono
                else:
                    remote = ()
                    if mode == "ffn-tcp-test":
                        routes = command[command.index("--ffn-endpoints") + 1].split(";")
                        self.assertEqual(len(routes), 6)
                        remote = tuple(i for i, route in enumerate(routes) if route != "local")
                        self.assertEqual(remote, (1, 4))
                        self.assertTrue(all(len(routes[i].split(",")) == 2 for i in remote))
                    actual = result(remote)[3]
                    self.assertTrue(all(not (Path(cwd) / f"ffn_down_{i}").exists() for i in remote))
                return 0, json.dumps(actual).encode(), b""
            with patch.object(private.OwnedProcess, "start", side_effect=start), \
                    patch.object(local, "invoke", side_effect=invoke), \
                    patch.object(ffn, "unavailable_check") as negative:
                summary = ffn.validate(args)
            self.assertEqual(summary["status"], "passed", summary)
            self.assertEqual(len(created), 16)
            self.assertEqual(set(selected_layers), {1, 4})
            self.assertTrue(all(p.closed and p.success for p in created))
            self.assertEqual(modes, ["monolithic", "fragments", "ffn-tcp-test"] * 2)
            self.assertEqual([c["plan"] for c in summary["cases"]], ["local", "mixed"] * 2)
            self.assertTrue(all(c["ffn_down_calls"] == [3] * 6 for c in summary["cases"]))
            self.assertEqual(summary["peak_live_elf_workers"], 6)
            self.assertEqual(summary["remote_ffn_layers"], [1, 4])
            self.assertFalse(summary["distinct_hosts_verified"])
            self.assertFalse(summary["network_namespaces_verified"])
            negative.assert_called_once()
            for forbidden in ("private_key", "key.key", "PRIVATE KEY", "issuer/ca.key"):
                self.assertNotIn(forbidden, json.dumps(summary))

    def test_invalid_preflight_never_launches_or_connects(self):
        changes = ("public_worker", "same_ip", "trust", "ephemeral", "reference_hash", "head_only",
                   "missing_layer", "mixed_tensor", "layer_order", "bad_dimensions", "aggregate_budget",
                   "duplicate_remote", "out_of_range_remote", "worker_quota", "missing_credentials")
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                args, report, _, _ = prepare(Path(directory))
                if change == "public_worker": args.worker_ip = "8.8.8.8"
                elif change == "same_ip": args.worker_ip = args.driver_ip
                elif change == "trust": args.trusted_generated_artifacts = False
                elif change == "ephemeral": args.test_ephemeral_ports = False
                elif change == "reference_hash": args.reference_sha256 = "0" * 64
                elif change == "duplicate_remote": args.remote_layers = "1,1"
                elif change == "out_of_range_remote": args.remote_layers = "6"
                elif change == "worker_quota": args.remote_layers = "0,1,4,5"
                elif change == "missing_credentials": args.credentials_root = Path(directory) / "absent"
                else:
                    if change == "head_only": report["format"] = "bml-native-head-fragments-v1"
                    elif change == "missing_layer": report["ffn_down"].pop()
                    elif change == "mixed_tensor": report["ffn_down"][4]["fragments"][0]["descriptor"]["tensor_name"] = "blk.1.ffn_down.weight"
                    elif change == "layer_order": report["ffn_down"].reverse()
                    elif change == "bad_dimensions": report["ffn_down"][4]["cols"] += 1
                    else: report["aggregate_fragment_weight_bytes"] += 4
                    (args.bundle / "build-report.json").write_text(json.dumps(report))
                    args.build_report_sha256 = local.sha256(args.bundle / "build-report.json")
                with patch.object(private.OwnedProcess, "start") as start, patch.object(ffn.socket, "socket") as sock:
                    summary = ffn.validate(args)
                self.assertEqual(summary["status"], "failed")
                start.assert_not_called()
                sock.assert_not_called()

    def test_unavailable_endpoint_uses_selected_layer_and_owned_nonlistening_port(self):
        with tempfile.TemporaryDirectory() as directory:
            args, report, _, _ = prepare(Path(directory))
            remote = (1, 4)
            creds = ffn.verify_group_credentials(args.credentials_root, remote, report["workers"])
            _, identities = local.verify_bundle(args.bundle, args.build_report_sha256)
            staged = ffn.stage_plan(args.bundle, Path(directory) / "mixed", report, identities, creds, remote)
            reservation = MagicMock()
            reservation.__enter__.return_value = reservation
            reservation.getsockname.return_value = (WORKER_IP, 32123)
            proxies, layers = [], []
            def start(*positional, **keywords):
                self.assertEqual(keywords["unavailable_port"], 32123)
                layers.append(positional[0])
                proxy = MagicMock()
                proxy.ready = {"address": f"127.0.0.1:{33000 + len(proxies)}"}
                proxy.stderr = io.BytesIO(b"private transport error: private TCP connect failed\n")
                proxy.process.returncode = 1
                proxies.append(proxy)
                return proxy
            def invoke(driver, identities, arguments, deadline, summary, label):
                routes = arguments[arguments.index("--ffn-endpoints") + 1].split(";")
                self.assertEqual(tuple(i for i, route in enumerate(routes) if route != "local"), remote)
                return 1, b"", b"fragment TCP failed"
            summary = {"commands": [], "failure_checks": [], "processes": []}
            entry = {"request": result(remote)[0]}
            with patch.object(ffn.socket, "socket", return_value=reservation), \
                    patch.object(ffn, "start_remote", side_effect=start), \
                    patch.object(ffn, "invoke_driver", side_effect=invoke), \
                    patch.object(private, "close_processes") as cleanup:
                ffn.unavailable_check(remote, entry, report, identities, staged, creds, Path(directory), args,
                                      private.Deadline(30), summary)
            reservation.bind.assert_called_once_with((WORKER_IP, 0))
            reservation.listen.assert_not_called()
            self.assertEqual(layers, [1, 1, 4, 4])
            cleanup.assert_called_once()
            self.assertEqual(summary["failure_checks"][0]["first_unavailable_layer"], 1)
            self.assertEqual(summary["failure_checks"][0]["stdout_bytes"], 0)
            self.assertTrue(summary["failure_checks"][0]["reserved_own_nonlistening_endpoint"])
            self.assertFalse(summary["failure_checks"][0]["local_remote_ffn_elf_present"])
            for code, stdout in ((0, b""), (1, b"{}")):
                with self.subTest(code=code, stdout=stdout), \
                        patch.object(ffn.socket, "socket", return_value=reservation), \
                        patch.object(ffn, "start_remote", side_effect=start), \
                        patch.object(ffn, "invoke_driver", return_value=(code, stdout, b"fragment TCP failed")), \
                        patch.object(private, "close_processes"), self.assertRaises(ValueError):
                    ffn.unavailable_check(remote, entry, report, identities, staged, creds, Path(directory), args,
                                          private.Deadline(30), summary)


if __name__ == "__main__":
    unittest.main()
