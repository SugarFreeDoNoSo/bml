"""Content-addressed Qwen4 DAG and graph slices, published after the expert bank."""
import argparse
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import time

if __package__:
    from .s3_artifacts import CHUNK, HEX, LIMIT, client, require, sha
else:
    from s3_artifacts import CHUNK, HEX, LIMIT, client, require, sha

SCHEMA = "q4-dag-v1"


def layout(plan, bank, size):
    lines = plan.splitlines()
    tag, key, length, cut, count, parts = lines[0].split()
    split, n = int(cut), int(count)
    require(tag == "BMLXDAG1" and key == bank and HEX.fullmatch(bank)
            and int(length) == size and 0 < size <= 128 << 30 and 0 < split < 40
            and 242 <= n <= 243 and int(parts) == (size + LIMIT-1)//LIMIT
            and len(lines) == 1+n+int(parts), "DAG header")
    cursor = 1
    state = 1
    require(lines[1] == "E 0 0 0 0", "embedding")
    for layer in range(40):
        if lines[cursor+1].startswith("P "):
            require(lines[cursor+1] == f"P {layer} {state} 0 0", "PLE edge")
            cursor += 1
            state = cursor
        for kind, join in (("M", "R"), ("F", "T")):
            mix, op, combine = lines[cursor+1:cursor+4]
            allowed = ("L", "Q") if kind == "M" else ("X",)
            require(mix == f"{kind} {layer} {state} 0 0"
                    and op in [f"{k} {layer} {cursor+1} 0 0" for k in allowed]
                    and combine == f"{join} {layer} {state} {cursor+2} {cursor+1}", "DAG edge")
            cursor += 3
            state = cursor
    require(cursor+1 == n and lines[n] == f"H 39 {state} 0 0", "head")
    masks = [int(v) for v in lines[n+1:]]
    require(masks[0] == 3 and set(masks) <= {1, 2, 3}, "part owners")
    return masks


def publish(s3, bucket, folder, program):
    start = time.monotonic()
    plan = program.read_text()
    bank = json.loads((folder/"plan.json").read_bytes())["manifest"]
    source = folder/"core.bmlx"
    size = source.stat().st_size
    masks = layout(plan, bank, size)
    expected = (folder/"core.sha256").read_text().split()[0]
    whole = hashlib.sha256()
    parts = []

    def put(key, content, digest):
        s3.put_object(Bucket=bucket, Key=f"q4/graph/{key}", Body=content,
                      ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode())

    with closing(s3.get_object(Bucket=bucket, Key=f"q4/{bank}/manifest.json")["Body"]) as f:
        require(sha(f.read(1048577)) == bank, "unpublished expert bank")
    with source.open("rb") as f:
        for i, mask in enumerate(masks):
            data = f.read(LIMIT)
            require(len(data) == min(LIMIT, size-i*LIMIT), "incomplete image")
            whole.update(data)
            digest = sha(data)
            put(f"{expected}/{i}.bmlx", data, digest)
            parts.append(digest)
    require(whole.hexdigest() == expected, "unexpected image")
    doc = dict(schema=SCHEMA, bank=bank, size=size, core=expected, dag=plan, parts=parts)
    data = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
    key = sha(data)
    put(f"{key}.json", data, key)
    print(f"GRAPH_STORE release={key} bytes={size} parts={len(parts)} "
          f"seconds={time.monotonic()-start:.6f}", flush=True)
    return key


def restore(s3, bucket, key, bank, stage, folder, readers=None, cache=None):
    start = time.monotonic()
    require(HEX.fullmatch(key) and stage in (1, 2, 3), "release or stage")
    with closing(s3.get_object(Bucket=bucket, Key=f"q4/graph/{key}.json")["Body"]) as f:
        data = f.read(1048577)
    require(len(data) <= 1048576 and sha(data) == key, "release digest")
    doc = json.loads(data)
    size, core = doc["size"], doc["core"]
    require(doc["schema"] == SCHEMA and doc["bank"] == bank and HEX.fullmatch(core)
            and type(size) is int, "release binding")
    masks = layout(doc["dag"], bank, size)
    require(len(doc["parts"]) == len(masks), "part count")
    if readers is not None or cache is not None:
        if __package__:
            from .graph_io import restore_parts
        else:
            from graph_io import restore_parts
        return restore_parts(s3, bucket, doc, masks, stage, folder, LIMIT,
                             1 if readers is None else readers, cache)
    path = folder/"weights.map"
    count = total = 0
    whole = hashlib.sha256()
    # The pinned backend needs original offsets. Only this stage's extents are populated.
    with path.open("xb") as target:
        target.truncate(size)
        for i, mask in enumerate(masks):
            if not mask & stage:
                continue
            target.seek(i*LIMIT)
            length = min(LIMIT, size-i*LIMIT)
            part = s3.get_object(Bucket=bucket, Key=f"q4/graph/{core}/{i}.bmlx")
            h = hashlib.sha256()
            received = 0
            with closing(part["Body"]) as src:
                require(part["ContentLength"] == length, "part length")
                while chunk := src.read(CHUNK):
                    received += len(chunk)
                    require(received <= length, "part overflow")
                    h.update(chunk)
                    if stage == 3:
                        whole.update(chunk)
                    target.write(chunk)
            require(received == length and h.hexdigest() == doc["parts"][i], "part digest")
            total += received
            count += 1
        require(stage != 3 or whole.hexdigest() == core, "image digest")
    os.chmod(path, 0o400)
    (folder/"graph.dag").write_text(doc["dag"])
    print(f"GRAPH_GET stage={stage} parts={count} bytes={total} "
          f"seconds={time.monotonic()-start:.6f}", flush=True)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("deployment", type=Path)
    cli.add_argument("program", type=Path)
    cli.add_argument("--bucket", required=True)
    cli.add_argument("--region", default="us-east-2")
    args = cli.parse_args()
    publish(client(args.region), args.bucket, args.deployment, args.program)
