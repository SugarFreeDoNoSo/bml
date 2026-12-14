"""Seal an offline Qwen4 expert bank, publish it, or feed one single-thread worker."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

HEADER = struct.Struct("<8I")
MAGIC, VERSION, READY, BUNDLE = 0x584C4D42, 2, 3, 8
LIMIT = 256 * 1024 * 1024
CHUNK = 2 * 1024 * 1024
SCHEMA = "bmlx-qwen4-experts-v1"
MODEL = Path(__file__).with_name("weights.sha256")
HEX = re.compile("[0-9a-f]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    return [line.split()[0] for line in MODEL.read_text().splitlines()]


def validate(data, digest, nodes):
    require(sha(data) == digest, "manifest digest")
    doc = json.loads(data)
    require(nodes in (4, 16) and doc["schema"] == SCHEMA and doc["workers"] == nodes
            and doc["model"] == sources() and len(doc["shards"]) == nodes, "model or topology")
    for node, parts in enumerate(doc["shards"]):
        require(0 < len(parts) <= 1024, "shard count")
        for index, item in enumerate(parts):
            require(item["file"] == f"w{node}-{index}.bmlx" and HEX.fullmatch(item["sha256"])
                    and type(item["bytes"]) is int and 64 < item["bytes"] <= LIMIT, "artifact")
    return doc


def seal(directory, nodes):
    start = time.monotonic()
    shards = []
    for node in range(nodes):
        parts = []
        while (path := directory / f"w{node}-{len(parts)}.bmlx").exists():
            size = path.stat().st_size
            require(64 < size <= LIMIT, "bundle size")
            digest = hashlib.sha256()
            with path.open("rb") as f:
                header = f.read(HEADER.size)
                tag, ver, kind, owner, dtype, row, count, length = HEADER.unpack(header)
                require((tag, ver, kind, owner, dtype, row) == (MAGIC, VERSION, BUNDLE, node, 0, 0)
                        and count > 0 and length + HEADER.size == size, "bundle header")
                digest.update(header)
                while chunk := f.read(CHUNK):
                    digest.update(chunk)
            parts.append(dict(file=path.name, bytes=size, sha256=digest.hexdigest()))
        shards.append(parts)
    count = sum(map(len, shards))
    require(count == len(list(directory.glob("*.bmlx"))), "extra or missing bundle")
    doc = dict(schema=SCHEMA, workers=nodes, model=sources(), shards=shards)
    data = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    digest = sha(data)
    validate(data, digest, nodes)
    with (directory / "manifest.json").open("xb") as f:
        f.write(data)
    print(f"SEALED manifest={digest} objects={count} seconds={time.monotonic()-start:.6f}", flush=True)
    return digest


def client(region):
    import boto3
    from botocore.config import Config
    return boto3.client("s3", region_name=region, config=Config(
        connect_timeout=8, read_timeout=60, retries={"mode": "standard", "total_max_attempts": 4},
        request_checksum_calculation="when_required", response_checksum_validation="when_required"))


def publish(s3, bucket, directory, nodes):
    start = time.monotonic()
    data = (directory / "manifest.json").read_bytes()
    digest = sha(data)
    doc = validate(data, digest, nodes)

    def put(name, body, checksum):
        # Single PUT. S3 rejects a changed local file before manifest publication.
        s3.put_object(Bucket=bucket, Key=f"q4/{digest}/{name}", Body=body,
                      ChecksumSHA256=base64.b64encode(bytes.fromhex(checksum)).decode())

    def send(part):
        with (directory / part["file"]).open("rb") as f:
            put(part["file"], f, part["sha256"])
        return part["bytes"]

    parts = [p for shard in doc["shards"] for p in shard]
    with ThreadPoolExecutor(max_workers=4) as pool:
        size = sum(pool.map(send, parts))
    put("manifest.json", data, digest)
    print(f"PUBLISHED manifest={digest} objects={len(parts)} bytes={size} "
          f"seconds={time.monotonic()-start:.6f}", flush=True)


def read_exact(conn, n):
    data = bytearray()
    while len(data) < n:
        chunk = conn.recv(n-len(data))
        require(chunk, "loader disconnected")
        data.extend(chunk)
    return bytes(data)


def download(s3, bucket, conn):
    tag, ver, kind, node, mode, row, nodes, size = HEADER.unpack(read_exact(conn, HEADER.size))
    require((tag, ver, kind, mode, row, size) == (MAGIC, VERSION, READY, 1, 0, 0)
            and node < nodes and nodes in (4, 16), "worker handshake")
    digest = read_exact(conn, 64).decode("ascii")
    require(HEX.fullmatch(digest), "manifest ID")
    get_ns = 0

    def get(name):
        return s3.get_object(Bucket=bucket, Key=f"q4/{digest}/{name}")

    begin = time.monotonic_ns()
    with closing(get("manifest.json")["Body"]) as body:
        data = body.read(1024*1024+1)
    get_ns += time.monotonic_ns() - begin
    require(len(data) <= 1024*1024, "oversized manifest")
    parts = validate(data, digest, nodes)["shards"][node]
    for part in parts:
        h = hashlib.sha256()
        begin = time.monotonic_ns()
        response = get(part["file"])
        get_ns += time.monotonic_ns() - begin
        with closing(response["Body"]) as body:
            require(response["ContentLength"] == part["bytes"], "object length")
            received = 0
            while True:
                begin = time.monotonic_ns()
                chunk = body.read(CHUNK)
                get_ns += time.monotonic_ns() - begin
                if not chunk:
                    break
                received += len(chunk)
                require(received <= part["bytes"], "object overflow")
                h.update(chunk)
                conn.sendall(chunk)
            require(received == part["bytes"] and h.hexdigest() == part["sha256"], "object digest")
    # A worker cannot enter the inference loop until this receipt and full row coverage.
    conn.sendall(HEADER.pack(MAGIC, VERSION, READY, node, 0, 0, len(parts), 8)
                 + struct.pack("<Q", get_ns//1000))


def run(s3, bucket, binary, host):
    parent, child = socket.socketpair()
    with parent, child:
        fd = child.fileno()
        parent.settimeout(480)
        with subprocess.Popen([binary, host, str(fd)], pass_fds=(fd,)) as worker:
            child.close()
            try:
                download(s3, bucket, parent)
                parent.close()
                if worker.wait() != 0:
                    raise RuntimeError("worker failed")
            except BaseException:
                worker.kill()
                raise


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for op in ("seal", "publish", "run"):
        cmd = sub.add_parser(op)
        if op != "run":
            cmd.add_argument("directory", type=Path)
            cmd.add_argument("--workers", type=int, choices=[4, 16], default=4)
        else:
            cmd.add_argument("worker")
            cmd.add_argument("host")
        if op != "seal":
            cmd.add_argument("--bucket", required=True)
            cmd.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    if args.action == "seal":
        seal(args.directory, args.workers)
    elif args.action == "publish":
        publish(client(args.region), args.bucket, args.directory, args.workers)
    else:
        run(client(args.region), args.bucket, args.worker, args.host)


if __name__ == "__main__":
    main()
