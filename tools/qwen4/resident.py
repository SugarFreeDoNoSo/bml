"""Launch one verified, resident BMLX stage using a bounded anonymous pipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

if __package__:
    from .s3_artifacts import CHUNK, require, validate
else:
    from s3_artifacts import CHUNK, require, validate


def stream_bank(directory, manifest, digest, budget, sink):
    shards = manifest["shards"]
    parts = [item for shard in shards for item in shard]
    total = sum(item["bytes"] for item in parts)
    require(0 < total <= budget <= 128 << 30, "expert memory budget")
    sink.write(struct.pack("<4Q", len(shards), len(parts), total, budget))
    for node, shard in enumerate(shards):
        for item in shard:
            sha = hashlib.sha256()
            with (directory/item["file"]).open("rb") as f:
                remaining = item["bytes"]
                while remaining:
                    data = f.read(min(remaining, CHUNK))
                    require(data, "short bundle")
                    if remaining == item["bytes"]:
                        require(len(data) >= 32 and struct.unpack_from("<I", data, 12)[0] == node,
                                "bundle owner")
                    sha.update(data)
                    sink.write(data)
                    remaining -= len(data)
                require(not f.read(1) and sha.hexdigest() == item["sha256"], "bundle digest")
    sink.write(digest.encode("ascii"))


def verify_file(path, digest):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            sha.update(block)
    require(sha.hexdigest() == digest, f"identity mismatch: {path.name}")


def launch(args):
    root = args.deployment.resolve()
    plan = json.loads((root/"plan.json").read_text())
    require(plan["format"] == "BMLXQ4G1" and plan["manifest"] == args.bank, "deployment plan")
    directory = root/"experts"
    manifest = validate((directory/"manifest.json").read_bytes(), args.bank, plan["workers"])
    verify_file(root/"graph.dag", args.dag)
    verify_file(root/"core.bmlx", args.core)
    env = dict(os.environ, BMLX_STAGE="3", BMLX_PROGRAM=str(root/"graph.dag"),
               BMLX_S3_MANIFEST_SHA256=args.bank)
    with subprocess.Popen([args.binary.resolve(), root/"core.bmlx", "--resident"],
                          env=env, stdin=subprocess.PIPE) as child:
        try:
            with child.stdin:
                stream_bank(directory, manifest, args.bank, args.budget, child.stdin)
            return child.wait()
        finally:
            if child.poll() is None:
                child.kill()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("deployment", type=Path)
    cli.add_argument("--budget", type=int, required=True, help="expert bank byte limit")
    for key in ("core", "dag", "bank"):
        cli.add_argument("--"+key, required=True, help="trusted SHA-256")
    raise SystemExit(launch(cli.parse_args()))
