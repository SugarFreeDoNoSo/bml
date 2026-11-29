#!/usr/bin/env python3
"""Offline manifest-to-task/identity/listener mapping; never starts any role.

This emits a reviewable plan, not AWS definitions, network discovery, port
reservations, credential issuing, deployment or proof that two hosts exist.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import fragment_private_transport as transport
import prepare_ffn_pilot as preparation
import validate_ffn_fragment_private as ffn
import validate_fragment_elf as local


def credential_pins(values, remote_layers):
    pins = {}
    for value in values:
        layer, separator, digest = value.partition(":")
        local.require(separator and layer.isdecimal() and str(int(layer)) == layer, "invalid credential manifest pin")
        number = int(layer)
        local.require(number not in pins, "duplicate credential manifest pin")
        pins[number] = local.digest(digest)
    local.require(set(pins) == set(remote_layers), "credential pins must cover exactly the remote layers")
    return pins


def make_plan(args):
    bundle = preparation.checked_path(args.bundle)
    report, identities = local.verify_bundle(bundle, args.build_report_sha256)
    blocks, workers = ffn.model_layout(report)
    remote = ffn.select_remote_layers(args.remote_layers, blocks, workers)
    if not args.synthetic_fixture:
        local.require(report.get("source_sha256") == preparation.STORIES_SHA256
                      and type(report.get("source_bytes")) is int
                      and report["source_bytes"] == preparation.STORIES_BYTES,
                      "real pilot requires pinned Stories15M preparation")
    transport.private_ipv4(args.worker_ip)
    transport.private_ipv4(args.driver_ip)
    local.require(args.topology in ("single-task", "two-tasks"), "unsupported topology")
    local.require((args.driver_ip == args.worker_ip) == (args.topology == "single-task"),
                  "single-task needs one private IP; two-task plan needs two distinct private IPs")
    count = len(remote) * workers
    for value in (args.worker_port_base, args.proxy_port_base):
        local.integer(value, 1024, 65535 - count + 1, "unprivileged port range")
    worker_ports = list(range(args.worker_port_base, args.worker_port_base + count))
    proxy_ports = list(range(args.proxy_port_base, args.proxy_port_base + count))
    local.require(len(set(worker_ports + proxy_ports)) == 2 * count, "listener port ranges overlap")
    credential_root = preparation.checked_path(args.credentials)
    pins = credential_pins(args.credential_manifest_sha256, remote)
    for layer, digest in pins.items():
        local.read_json(credential_root / f"ffn_down_{layer}/manifest.json", digest)
    credentials = ffn.verify_group_credentials(credential_root, remote, workers)
    for layer, digest in pins.items():
        local.require(local.sha256(credential_root / f"ffn_down_{layer}/manifest.json") == digest,
                      "credential manifest changed while planning")
    driver_task = "task-0-driver"
    worker_task = driver_task if args.topology == "single-task" else "task-1-workers"
    mappings, endpoints = [], ["local"] * blocks
    for layer in remote:
        manifest, _ = credentials[layer]
        group_endpoints = []
        for index in range(workers):
            slot = len(mappings)
            worker_role = f"worker-{index}"
            relative = f"ffn_down_{layer}/fragment_{index}"
            descriptor = deepcopy(report["ffn_down"][layer]["fragments"][index]["descriptor"])

            def tls(own, peer):
                directory = f"/run/identities/ffn_down_{layer}/{own}"
                return {"ca_file": directory + "/ca.crt", "cert_file": directory + "/cert.crt",
                        "key_file": directory + "/key.key",
                        "peer_cert_sha256": manifest["roles"][peer]["certificate_sha256"],
                        "server_name": manifest["roles"][peer]["server_name"]}

            common = {"version": 1, "run_id": manifest["run_id"], "descriptor": descriptor,
                      "port": worker_ports[slot], "startup_seconds": 120}
            worker_config = transport.validate_config({**common, "tls": tls(worker_role, "driver"),
                "elf_file": f"/artifacts/run/{relative}", "elf_sha256": identities[relative]["sha256"],
                "bind_ip": args.worker_ip, "allowed_peer_ips": [args.driver_ip],
                "bootstrap_peer_from_certificate": False}, "worker")
            client_config = transport.validate_config({**common, "tls": tls("driver", worker_role),
                "peer_ip": args.worker_ip, "source_ip": args.driver_ip,
                "listen_ip": "127.0.0.1", "listen_port": proxy_ports[slot]}, "client")
            group_endpoints.append(f"127.0.0.1:{proxy_ports[slot]}")
            stem = f"layer-{layer}-worker-{index}"
            mappings.append({"layer": layer, "worker": index, "elf": relative,
                "elf_identity": identities[relative], "credential_manifest_sha256": pins[layer],
                "ca_certificate_sha256": manifest["ca_certificate_sha256"],
                "worker_certificate_sha256": manifest["roles"][worker_role]["certificate_sha256"],
                "driver_certificate_sha256": manifest["roles"]["driver"]["certificate_sha256"],
                "worker_task": worker_task, "client_task": driver_task,
                "worker_config_file": stem + ".worker.json", "worker_config": worker_config,
                "client_config_file": stem + ".client.json", "client_config": client_config,
                "worker_entrypoint": ["python", "/opt/bml/fragment_private_transport.py", "worker",
                                      "--private-ipv4", "--config", f"/run/plan/{stem}.worker.json"],
                "client_entrypoint": ["python", "/opt/bml/fragment_private_transport.py", "client",
                                      "--private-ipv4", "--config", f"/run/plan/{stem}.client.json"]})
        endpoints[layer] = ",".join(group_endpoints)
    remote_files = {item["elf"] for item in mappings}
    driver_files = sorted(set(identities) - remote_files)
    rounds = [{"ordinal": layer, "projection": f"blk.{layer}.ffn_down.weight",
               "location": "remote" if layer in remote else "local", "workers": workers,
               "rows": report["ffn_down"][layer]["rows"], "cols": report["ffn_down"][layer]["cols"]}
              for layer in range(blocks)]
    rounds.append({"ordinal": blocks, "projection": report["fragments"][0]["descriptor"]["tensor_name"],
                   "location": "local", "workers": workers, "rows": report["head_rows"], "cols": report["head_cols"]})
    result = {"format": "bml-ffn-pilot-offline-plan-v1", "execution": "not-run",
        "model_evidence": "synthetic-fixture-only" if args.synthetic_fixture else "pinned-Stories15M-build-manifest",
        "build_report_sha256": args.build_report_sha256, "source_sha256": report["source_sha256"],
        "source_bytes": report.get("source_bytes"), "block_count": blocks, "workers_per_projection": workers,
        "topology": args.topology, "distinct_hosts_verified": False, "distinct_az_verified": False,
        "distinct_az_required_before_distributed_acceptance": args.topology == "two-tasks",
        "driver_task": driver_task, "worker_task": worker_task, "driver_runtime_elfs": driver_files,
        "remote_runtime_elfs": sorted(remote_files), "remote_layers": list(remote),
        "local_layers": [layer for layer in range(blocks) if layer not in remote],
        "listeners": mappings, "projection_rounds_per_forward_position": rounds,
        "projection_round_count": blocks + 1, "remote_projection_round_count": len(remote),
        "projection_worker_requests_per_forward_position": (blocks + 1) * workers,
        "remote_worker_requests_per_forward_position": count,
        "peak_elf_worker_bound": (len(remote) + 1) * workers,
        "round_semantics": "layer order, then head; workers in one group may run concurrently; barrier before next group",
        "excluded_from_projection_rounds": ["embedding", "normalization", "attention", "FFN gate/up", "residual"],
        "coordinator_entrypoint_prefix": ["/artifacts/run/coordinator", "--mode", "ffn-tcp-test",
                                          "--ffn-endpoints", ";".join(endpoints)],
        "lifecycle": "one fresh worker and proxy process per mapping per generation case; wait for readiness; no multiplexer",
        "mount_contract": "read-only assigned ELF files and separate role TLS files; no GGUF, build/, issuer or runtime IAM",
        "authorization": "plan only; image publication, task/network/identity provisioning and paid execution require separate permission"}
    result["plan_sha256"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":"),
                                                       allow_nan=False).encode()).hexdigest()
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for flag in ("--bundle", "--credentials"):
        result.add_argument(flag, type=Path, required=True)
    for flag in ("--build-report-sha256", "--driver-ip", "--worker-ip", "--remote-layers"):
        result.add_argument(flag, required=True)
    result.add_argument("--credential-manifest-sha256", action="append", required=True,
                        help="repeat exact layer:sha256 once per remote layer")
    result.add_argument("--topology", choices=("single-task", "two-tasks"), default="two-tasks")
    result.add_argument("--worker-port-base", type=int, default=44761)
    result.add_argument("--proxy-port-base", type=int, default=45761)
    result.add_argument("--synthetic-fixture", action="store_true", help="explicitly label non-model metadata controls")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(make_plan(args), indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError) as error:
        print(f"FFN offline plan rejected: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
