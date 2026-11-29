#!/usr/bin/env python3
"""Offline preparation of the one pinned Stories15M F32 native FFN pilot.

No downloads, inference, credentials, Docker or cloud operations. A successful
receipt authenticates preparation only, never generation or distributed parity.
Run from a trusted, unchanged workspace; the compiler is separately hash-pinned.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys

import validate_fragment_elf as local


STORIES_BYTES = 98_357_920
STORIES_SHA256 = "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a"
CHUNK_BYTES = 1024 * 1024
RECEIPT_FORMAT = "bml-stories15m-ffn-preparation-v1"


def checked_path(value):
    path = Path(value).absolute()
    local.require(path != Path("/") and ".." not in path.parts, "invalid preparation path")
    for component in (path, *path.parents):
        local.require(not component.is_symlink(), "preparation paths must not contain symlinks")
    return path


def fingerprint(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def verify_fd(fd, expected_fingerprint=None):
    before = os.fstat(fd)
    local.require(stat.S_ISREG(before.st_mode), "model must be a regular file")
    local.require(before.st_size == STORIES_BYTES, "Stories15M exact byte length mismatch")
    if expected_fingerprint is not None:
        local.require(fingerprint(before) == expected_fingerprint, "model changed during preparation")
    os.lseek(fd, 0, os.SEEK_SET)
    digest, count = hashlib.sha256(), 0
    while chunk := os.read(fd, CHUNK_BYTES):
        count += len(chunk)
        local.require(count <= STORIES_BYTES, "model grew while hashing")
        digest.update(chunk)
    local.require(count == STORIES_BYTES, "model changed while hashing")
    local.require(fingerprint(os.fstat(fd)) == fingerprint(before), "model changed while hashing")
    local.require(digest.hexdigest() == STORIES_SHA256, "Stories15M exact SHA-256 mismatch")
    os.lseek(fd, 0, os.SEEK_SET)
    return fingerprint(before)


@contextmanager
def verified_model(path):
    path = checked_path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        identity = verify_fd(fd)
        yield fd, identity
    finally:
        os.close(fd)


def source_receipt():
    return {"format": RECEIPT_FORMAT, "source_sha256": STORIES_SHA256,
            "source_bytes": STORIES_BYTES, "execution": "not-run"}


def distinct_outputs(args):
    paths = [checked_path(getattr(args, name)) for name in
             ("output", "runtime_output", "log_dir", "target")]
    for i, first in enumerate(paths):
        for second in paths[i + 1:]:
            local.require(first != second and first not in second.parents and second not in first.parents,
                          "preparation output, runtime, logs and target must be separate trees")
    for path in paths[:3]:
        local.require(not path.exists(), "preparation destination already exists")
    return paths


def run_compiler(command, log_dir, model_fd, timeout):
    """Keep build diagnostics on disk, and terminate only our own child group."""
    with (log_dir / "compiler.stdout").open("xb") as stdout, \
            (log_dir / "compiler.stderr").open("xb") as stderr:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   pass_fds=(model_fd,), start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise ValueError("compiler deadline exceeded; partial output and logs preserved") from None
    local.require(code == 0, "compiler failed; partial output and logs preserved")


def stage_runtime(bundle, destination, report_hash, identities):
    """Copy only a verified report and its ELF allowlist; never build resources."""
    destination.mkdir(mode=0o700, parents=True)
    shutil.copyfile(bundle / "build-report.json", destination / "build-report.json")
    (destination / "build-report.json").chmod(0o444)
    for relative, identity in identities.items():
        target = destination / "run" / relative
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(bundle / "run" / relative, target)
        target.chmod(0o555)
        local.elf_identity(target, identity["sha256"], identity["bytes"])
    report, actual = local.verify_bundle(destination, report_hash)
    local.require(actual == identities, "runtime staging identity mismatch")
    expected = {"build-report.json"} | {f"run/{name}" for name in identities}
    actual_files = {str(path.relative_to(destination)) for path in destination.rglob("*") if path.is_file()}
    local.require(actual_files == expected, "unexpected runtime staging files")
    return report


def prepare(args):
    # Identity is checked before creating any directory or starting any process.
    with verified_model(args.model) as (fd, source_identity):
        if args.action == "verify":
            return source_receipt()
        output, runtime, logs, target = distinct_outputs(args)
        compiler = checked_path(args.bml_model)
        local.elf_identity(compiler, args.bml_model_sha256)
        local.integer(args.workers, 1, 8, "worker count")
        local.integer(args.timeout, 1, 1800, "compiler timeout")
        held_model = Path(f"/proc/self/fd/{fd}")
        local.require(held_model.exists(), "Linux /proc/self/fd is required for pinned model input")
        logs.mkdir(mode=0o700, parents=True)
        command = [str(compiler), "compile-fragments", "--model", str(held_model),
                   "--output", str(output), "--target", str(target),
                   "--workers", str(args.workers), "--scope", "head-ffn-down"]
        run_compiler(command, logs, fd, args.timeout)
        # Holding the descriptor prevents path substitution; postchecks also
        # reject in-place mutation. Inputs/workspace must remain owner-controlled.
        verify_fd(fd, source_identity)
        local.elf_identity(compiler, args.bml_model_sha256)
        report_hash = local.sha256(output / "build-report.json")
        report, identities = local.verify_bundle(output, report_hash)
        local.require(report.get("format") == "bml-native-head-ffn-fragments-v1"
                      and report.get("scope") == "head-ffn-down", "compiler emitted wrong fragment scope")
        local.require(type(report.get("source_bytes")) is int and report["source_bytes"] == STORIES_BYTES
                      and report.get("source_sha256") == STORIES_SHA256
                      and report.get("normalized_source_sha256") == STORIES_SHA256,
                      "compiler source identity differs from pinned Stories15M")
        local.require(report.get("workers") == args.workers, "compiler worker count mismatch")
        stage_runtime(output, runtime, report_hash, identities)
        receipt = {**source_receipt(), "status": "prepared", "build_report_sha256": report_hash,
                   "compiler_sha256": args.bml_model_sha256, "workers": args.workers,
                   "block_count": report["block_count"], "runtime_elfs": identities,
                   "runtime_payload": "build-report.json and allowlisted run ELF files only",
                   "runtime_external_gguf": False, "runtime_identity_keys": False}
        # Receipt/logs remain outside the runtime payload. No credential paths.
        (logs / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    subcommands = result.add_subparsers(dest="action", required=True)
    for action in ("verify", "compile"):
        sub = subcommands.add_parser(action)
        sub.add_argument("--model", type=Path, required=True)
        if action == "compile":
            for flag in ("--bml-model", "--output", "--runtime-output", "--log-dir", "--target"):
                sub.add_argument(flag, type=Path, required=True)
            sub.add_argument("--bml-model-sha256", required=True)
            sub.add_argument("--workers", type=int, default=2)
            sub.add_argument("--timeout", type=int, default=600)
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(prepare(args), sort_keys=True))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"FFN pilot preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
