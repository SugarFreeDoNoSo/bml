#!/usr/bin/env python3
"""Bounded same-host mTLS diagnostic for generated native FFN-down ELF groups.

The local plan delegates every FFN group over stdio. The mixed plan delegates
explicitly selected layers over the existing TLS 1.3/mTLS bridge and keeps all
remaining groups and the head local. Only two existing RFC1918 interfaces are used; this is
not distinct-host, namespace, filesystem-isolation, native-TLS or Lambda proof.
No model, network discovery, build, deployment or credential issuing occurs.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time

import fragment_private_transport as transport
import validate_fragment_elf as local
import validate_fragment_private as private


MAX_LIVE_ELF_WORKERS = 8


def model_layout(report):
    """Read only authenticated, structurally validated bundle metadata."""
    local.require(report.get("format") == "bml-native-head-ffn-fragments-v1",
                  "FFN private diagnostic requires a head-FFN bundle")
    blocks = local.integer(report.get("block_count"), 1, 31, "block count")
    workers = local.integer(report.get("workers"), 1, 8, "worker count")
    return blocks, workers


def validate_remote_layers(remote_layers, blocks, workers):
    local.require(type(remote_layers) is tuple and all(type(i) is int and 0 <= i < blocks for i in remote_layers)
                  and tuple(sorted(set(remote_layers))) == remote_layers, "invalid remote layer selection")
    # Remote groups persist while one local FFN/head group executes. Count ELF
    # workers, not TLS bridge processes; retain the coordinator's existing cap.
    local.require((len(remote_layers) + 1) * workers <= MAX_LIVE_ELF_WORKERS,
                  "remote plus transient local ELF worker budget exceeded (maximum 8)")
    return remote_layers


def select_remote_layers(text, blocks, workers):
    if text is None:
        layers = (blocks - 1,)
    else:
        local.require(isinstance(text, str) and len(text) <= 128
                      and re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", text),
                      "remote layers must be a bounded CSV of unique layer indices")
        parsed = tuple(map(int, text.split(",")))
        local.require(len(set(parsed)) == len(parsed), "duplicate remote layer")
        layers = tuple(sorted(parsed))
    return validate_remote_layers(layers, blocks, workers)


def verify_group_credentials(root, remote_layers, workers):
    """Require an independent issuer/run for each selected remote FFN group."""
    root = Path(root).absolute()
    private.reject_symlink_parents(root)
    result = {}
    for layer in remote_layers:
        result[layer] = private.verify_credentials(root / f"ffn_down_{layer}", workers=workers)
    manifests = [item[0] for item in result.values()]
    local.require(len({m["run_id"] for m in manifests}) == len(remote_layers),
                  "FFN groups must use distinct credential runs")
    local.require(len({m["ca_certificate_sha256"] for m in manifests}) == len(remote_layers),
                  "FFN groups must use distinct issuers")
    pins = [record["certificate_sha256"] for m in manifests for record in m["roles"].values()]
    local.require(len(set(pins)) == len(remote_layers) * (workers + 1),
                  "FFN groups must use distinct role certificates")
    return result


def copy_elf(bundle, relative, destination, identities):
    identity = identities[relative]
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copy2(bundle / "run" / relative, destination)
    local.elf_identity(destination, identity["sha256"], identity["bytes"])


def copy_tls(directory, role, manifest, paths):
    tls = directory / "tls"
    tls.mkdir(mode=0o700)
    for key, name in private.TLS_NAMES.items():
        private.private_copy(paths[role][key], tls / name)
    local.require(private.certificate_digest(tls / "cert.crt") == manifest["roles"][role]["certificate_sha256"],
                  "copied role certificate identity mismatch")
    local.require(private.certificate_digest(tls / "ca.crt") == manifest["ca_certificate_sha256"],
                  "copied issuer identity mismatch")
    local.require({p.name for p in tls.iterdir()} == set(private.TLS_NAMES.values()),
                  "unexpected runtime credential files")


def stage_plan(bundle, directory, report, identities, credentials, remote_layers):
    """Remote FFN ELFs never enter the coordinator directory; no issuer copied."""
    blocks, workers = model_layout(report)
    validate_remote_layers(remote_layers, blocks, workers)
    local.require(all(layer in credentials for layer in remote_layers), "missing remote group credentials")
    directory.mkdir(mode=0o700)
    driver = directory / "driver"
    driver.mkdir(mode=0o700)
    head_names = [record["file_name"] for record in report["fragments"]]
    for name in ("coordinator", *head_names):
        copy_elf(bundle, name, driver / name, identities)
    groups = {}
    for layer in range(blocks):
        relative = f"ffn_down_{layer}"
        if layer not in remote_layers:
            for index in range(workers):
                name = f"fragment_{index}"
                copy_elf(bundle, f"{relative}/{name}", driver / relative / name, identities)
            continue
        manifest, paths = credentials[layer]
        roles = {}
        for role in private.role_names(workers):
            target = directory / relative / role
            target.mkdir(mode=0o700, parents=True)
            copy_tls(target, role, manifest, paths)
            expected = {"tls"}
            if role != "driver":
                name = f"fragment_{int(role.split('-')[1])}"
                copy_elf(bundle, f"{relative}/{name}", target / name, identities)
                expected.add(name)
            local.require({p.name for p in target.iterdir()} == expected,
                          "unexpected role staging files")
            roles[role] = target
        groups[layer] = roles
        local.require(not (driver / relative).exists(), "remote FFN ELF leaked into coordinator stage")
    expected_driver = {"coordinator", *head_names} | {
        f"ffn_down_{i}" for i in range(blocks) if i not in remote_layers}
    local.require({p.name for p in driver.iterdir()} == expected_driver,
                  "coordinator stage contains unexpected resources")
    return driver, groups


def group_view(report, identities, layer):
    group = report["ffn_down"][layer]
    return {"fragments": group["fragments"]}, {
        record["file_name"]: identities[f"ffn_down_{layer}/{record['file_name']}"]
        for record in group["fragments"]}


def checked_parity(reference, mono, actual, case, report, remote_layers):
    blocks, workers = model_layout(report)
    validate_remote_layers(remote_layers, blocks, workers)
    local.require(actual.get("mode") == ("ffn-tcp-test" if remote_layers else "fragments"),
                  "FFN route mode mismatch")
    local.require(actual.get("source_sha256") == report["source_sha256"]
                  and mono.get("source_sha256") == report["source_sha256"], "FFN source identity mismatch")
    # Preserve the original result; reuse the established numerical comparator.
    comparable = deepcopy(actual)
    comparable["mode"] = "fragments"
    result = local.compare_outputs(reference, mono, comparable, case, report["head_rows"])
    positions = result["forward_positions"]
    local.validate_delegation_counts({"monolithic": mono, "fragments": comparable}, blocks, positions, workers)
    expected_routes = ["loopback-proxy" if i in remote_layers else "local" for i in range(blocks)]
    local.require(actual.get("ffn_down_routes") == expected_routes, "FFN route selection mismatch")
    for key, expected in (
            ("ffn_down_remote_calls", [positions if i in remote_layers else 0 for i in range(blocks)]),
            ("ffn_down_local_calls", [0 if i in remote_layers else positions for i in range(blocks)])):
        values = actual.get(key)
        local.require(type(values) is list and all(type(value) is int for value in values)
                      and values == expected, f"FFN route count mismatch: {key}")
    result.update(remote_ffn_layers=list(remote_layers), local_ffn_layers=[i for i in range(blocks) if i not in remote_layers],
                  ffn_down_calls=actual["ffn_down_calls"],
                  ffn_down_remote_calls=actual["ffn_down_remote_calls"],
                  ffn_down_local_calls=actual["ffn_down_local_calls"],
                  ffn_down_worker_requests=actual["ffn_down_worker_requests"],
                  head_calls=actual["head_calls"], head_worker_requests=actual["head_worker_requests"])
    return result


def start_remote(layer, index, report, identities, roles, manifest, args, output, prefix,
                 deadline, processes, unavailable_port=None):
    group_report, group_identities = group_view(report, identities, layer)
    if unavailable_port is None:
        config = private.configuration("worker", index, group_report, group_identities, roles,
                                       manifest, args.worker_ip, args.driver_ip)
        worker = private.launch_core("worker", config, prefix + f"-layer-{layer}-worker-{index}",
                                     output, roles, index, deadline, processes, args.worker_ip, args.driver_ip)
        port = int(worker.ready["address"].rsplit(":", 1)[1])
    else:
        port = unavailable_port
    config = private.configuration("client", index, group_report, group_identities, roles,
                                   manifest, args.worker_ip, args.driver_ip, port=port)
    proxy = private.launch_core("client", config, prefix + f"-layer-{layer}-client-{index}",
                                output, roles, index, deadline, processes, args.worker_ip, args.driver_ip)
    return proxy


def invoke_driver(driver, identities, arguments, deadline, summary, label):
    executable = driver / "coordinator"
    local.elf_identity(executable, identities["coordinator"]["sha256"], identities["coordinator"]["bytes"])
    command = [executable, *arguments]
    started = time.monotonic()
    result = local.invoke(command, driver, min(30, deadline.remaining(minimum=1)))
    summary["commands"].append({"label": label, "argv": list(map(str, command)), "exit_code": result[0],
                                "stdout_bytes": len(result[1]), "stderr_bytes": len(result[2]),
                                "elapsed_seconds": time.monotonic() - started})
    return result


def run_plan(name, remote_layers, entry, mono, report, identities, staged, credentials, output, args, deadline, summary):
    blocks, workers = model_layout(report)
    driver, groups = staged
    prefix = name + "-" + entry["request"]["name"]
    processes, endpoints = [], ["local"] * blocks
    succeeded = False
    try:
        for layer in remote_layers:
            values = []
            for index in range(workers):
                proxy = start_remote(layer, index, report, identities, groups[layer], credentials[layer][0],
                                     args, output, prefix, deadline, processes)
                values.append(proxy.ready["address"])
            endpoints[layer] = ",".join(values)
        mode = "ffn-tcp-test" if remote_layers else "fragments"
        route_args = ["--ffn-endpoints", ";".join(endpoints)] if remote_layers else []
        result = invoke_driver(driver, identities,
                               ["--mode", mode, *route_args, *local.case_args(entry["request"])],
                               deadline, summary, prefix)
        actual = local.success_json(result)
        local.save_json(output / (prefix + "-" + mode + ".json"), actual)
        compared = checked_parity(entry["result"], mono, actual, entry["request"], report, remote_layers)
        compared["plan"] = name
        summary["cases"].append(compared)
        succeeded = True
    finally:
        # Bootstrap is disabled for every role, so there is no credential-run
        # dependent stderr event; the existing cleanup checks remain unchanged.
        private.close_processes(processes, succeeded, deadline, next(iter(credentials.values()))[0],
                                args.driver_ip, summary)


def unavailable_check(remote_layers, entry, report, identities, staged, credentials, output, args, deadline, summary):
    """Reserve a port on our own selected interface without accepting/listening.

    No random/third-party endpoint is probed. The reservation remains open until
    the failed coordinator has returned, preventing another listener taking it.
    """
    driver, groups = staged
    blocks, workers = model_layout(report)
    validate_remote_layers(remote_layers, blocks, workers)
    local.require(bool(remote_layers), "unavailable check requires a remote group")
    processes = []
    proxy = None
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
            reservation.bind((args.worker_ip, 0))
            port = reservation.getsockname()[1]
            proxies, endpoints = [], ["local"] * blocks
            for layer in remote_layers:
                group_proxies = [start_remote(layer, index, report, identities, groups[layer], credentials[layer][0], args,
                                             output, "unavailable", deadline, processes, unavailable_port=port)
                                 for index in range(workers)]
                proxies.extend(group_proxies)
                endpoints[layer] = ",".join(p.ready["address"] for p in group_proxies)
            proxy = proxies[0]
            started = time.monotonic()
            code, stdout, stderr = invoke_driver(driver, identities,
                ["--mode", "ffn-tcp-test", "--ffn-endpoints", ";".join(endpoints), *local.case_args(entry["request"])],
                deadline, summary, "unavailable-remote")
            elapsed = time.monotonic() - started
            local.require(code != 0 and not stdout, "unavailable remote produced generation or success")
            local.require(elapsed < 30, "unavailable remote exceeded coordinator process deadline")
            local.require(b"fragment" in stderr.lower() or b"tcp" in stderr.lower(),
                          "unavailable remote lacks transport diagnostic")
            proxy.process.wait(timeout=min(5, deadline.remaining(minimum=1)))
            proxy.stderr.seek(0)
            error = proxy.stderr.read(private.MAX_CONTROL_BYTES + 1)
            local.require(proxy.process.returncode != 0 and len(error) <= private.MAX_CONTROL_BYTES
                          and b"private TCP connect failed" in error,
                          "unavailable private endpoint did not fail at the bridge connect")
            local.require(all(not (driver / f"ffn_down_{layer}").exists() for layer in remote_layers),
                          "unavailable remote had a local ELF fallback")
            summary["failure_checks"].append({"name": "unavailable-private-ffn",
                "first_unavailable_layer": remote_layers[0], "remote_ffn_layers": list(remote_layers),
                "exit_code": code, "stdout_bytes": len(stdout), "elapsed_seconds": elapsed,
                "coordinator_stderr": stderr[:2000].decode(errors="replace"),
                "bridge_stderr": error.decode(errors="replace"),
                "reserved_own_nonlistening_endpoint": True, "local_remote_ffn_elf_present": False})
    finally:
        private.close_processes(processes, False, deadline, next(iter(credentials.values()))[0],
                                args.driver_ip, summary)


def validate(args):
    output = Path(args.output).absolute()
    private.reject_symlink_parents(output)
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    started = time.monotonic()
    summary = {"status": "failed", "scope": "same-host-private-ipv4-mtls-native-ffn-fragments",
               "tls": "existing TLS1.3/mTLS Python bridge", "native_elf_tls": False,
               "distinct_hosts_verified": False, "network_namespaces_verified": False,
               "filesystem_isolation_verified": False, "real_model_validation_claimed": False,
               "symbolic_bmlx_evidence": False, "runtime_external_gguf": False,
               "coordinator_retains_full_model": True, "trusted_loopback_hop": True,
               "cases": [], "processes": [], "commands": [], "failure_checks": [],
               "stage": "preflight", "deadline_seconds": args.timeout}
    private.checkpoint(output, summary)
    try:
        local.require(args.trusted_generated_artifacts is True and args.test_ephemeral_ports is True,
                      "trusted artifacts and ephemeral diagnostic ports acknowledgments required")
        deadline = private.Deadline(args.timeout)
        transport.private_ipv4(args.worker_ip)
        transport.private_ipv4(args.driver_ip)
        local.require(args.worker_ip != args.driver_ip, "need two distinct existing private IPv4 interfaces")
        bundle = Path(args.bundle).absolute()
        private.reject_symlink_parents(bundle)
        report, identities = local.verify_bundle(bundle, args.build_report_sha256)
        blocks, workers = model_layout(report)
        remote_layers = select_remote_layers(getattr(args, "remote_layers", None), blocks, workers)
        route_plans = {"local": (), "mixed": remote_layers}
        references = local.read_json(args.reference_json, args.reference_sha256)
        local.require(isinstance(references, dict) and references.get("format_version") == 1
                      and references.get("source_sha256") == report["source_sha256"], "reference identity mismatch")
        entries = references.get("cases")
        local.require(isinstance(entries, list) and all(isinstance(entry, dict) for entry in entries),
                      "invalid reference cases")
        local.cases_from([entry.get("request") for entry in entries])
        for entry in entries:
            local.checked_run(entry.get("result"), entry["request"], report["head_rows"])
        credentials = verify_group_credentials(args.credentials_root, remote_layers, workers)
        (output / "configs").mkdir(mode=0o700)
        plans = {name: stage_plan(bundle, output / name, report, identities, credentials, layers)
                 for name, layers in route_plans.items()}
        summary.update(source_sha256=report["source_sha256"], build_report_sha256=args.build_report_sha256,
                       block_count=blocks, workers_per_group=workers,
                       head_shape=[report["head_rows"], report["head_cols"]],
                       ffn_shape=[report["head_cols"], report["feed_forward_length"]],
                       remote_ffn_layers=list(remote_layers),
                       route_plans={name: list(layers) for name, layers in route_plans.items()},
                       peak_live_elf_workers=(len(remote_layers) + 1) * workers,
                       max_live_elf_workers=MAX_LIVE_ELF_WORKERS,
                       reference_sha256=args.reference_sha256, artifacts=identities,
                       transport_source_sha256=local.sha256(transport.__file__),
                       private_addresses={"worker": args.worker_ip, "driver": args.driver_ip},
                       credentials={str(layer): {"run_id": manifest["run_id"],
                           "ca_certificate_sha256": manifest["ca_certificate_sha256"],
                           "roles": {role: {key: record[key] for key in ("server_name", "certificate_sha256")}
                                     for role, record in manifest["roles"].items()}}
                                    for layer, (manifest, _paths) in credentials.items()})
        for entry in entries:
            name = entry["request"]["name"]
            summary["stage"] = name + "-monolithic"
            private.checkpoint(output, summary)
            mono = local.success_json(invoke_driver(plans["local"][0], identities,
                ["--mode", "monolithic", *local.case_args(entry["request"])], deadline, summary, summary["stage"]))
            local.save_json(output / (name + "-monolithic.json"), mono)
            for plan, layers in route_plans.items():
                summary["stage"] = plan + "-" + name
                private.checkpoint(output, summary)
                run_plan(plan, layers, entry, mono, report, identities, plans[plan], credentials,
                         output, args, deadline, summary)
        summary["stage"] = "unavailable-private-ffn"
        private.checkpoint(output, summary)
        unavailable_check(remote_layers, entries[0], report, identities, plans["mixed"], credentials,
                          output, args, deadline, summary)
        deadline.remaining()
        summary.update(status="passed", stage="complete")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        summary["error"] = str(error)
    finally:
        summary["elapsed_seconds"] = time.monotonic() - started
        private.checkpoint(output, summary)
    return summary


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for flag in ("--bundle", "--reference-json", "--credentials-root", "--output"):
        result.add_argument(flag, type=Path, required=True)
    for flag in ("--build-report-sha256", "--reference-sha256", "--worker-ip", "--driver-ip"):
        result.add_argument(flag, required=True)
    result.add_argument("--timeout", type=int, default=240)
    result.add_argument("--remote-layers", help="unique comma-separated FFN layer indices (default: last layer); max 8 live ELF workers")
    result.add_argument("--trusted-generated-artifacts", action="store_true", required=True)
    result.add_argument("--test-ephemeral-ports", action="store_true", required=True)
    return result


def main(argv=None):
    try:
        summary = validate(parser().parse_args(argv))
        print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
        return 0 if summary["status"] == "passed" else 2
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
