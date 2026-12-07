"""Pack one expert slice from a local or HTTPS Safetensors shard (stdlib only)."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
from urllib.request import Request, urlopen

CAP = 24 * 1024
MAX_SOURCE_WINDOW = 1024 * 1024
HEADER = struct.Struct("<4sII")
PER_BLOCK = (CAP - HEADER.size) // 17
MAX_HEADER = 4 * 1024 * 1024


class Source:
    def __init__(self, location):
        self.location = location
        self.remote = location.startswith("https://")
        self.size = None if self.remote else os.path.getsize(location)

    def read(self, offset, length, *, limit=CAP):
        if not 0 < length <= limit <= MAX_SOURCE_WINDOW or offset < 0:
            raise ValueError("invalid window")
        if self.remote:
            end = offset + length - 1
            request = Request(self.location, headers={
                "Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=20) as response:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                     response.headers.get("Content-Range", ""))
                if response.status != 206 or not match:
                    raise ValueError("server did not supply a byte range")
                start, last, size = map(int, match.groups())
                if (start, last) != (offset, end) or last >= size:
                    raise ValueError("wrong response range")
                if self.size is not None and self.size != size:
                    raise ValueError("shard size changed")
                self.size = size
                data = response.read(length + 1)
        else:
            with open(self.location, "rb") as stream:
                stream.seek(offset)
                data = stream.read(length)
        if len(data) != length:
            raise ValueError("range length mismatch")
        return data


def tensor(header, name, base, size):
    entry = header[name]
    shape = entry["shape"]
    start, end = entry["data_offsets"]
    if (entry["dtype"] != "U8" or any(type(x) is not int or x <= 0 for x in shape)
            or type(start) is not int or type(end) is not int or start < 0
            or end - start != math.prod(shape) or base + end > size):
        raise ValueError(f"invalid packed tensor {name}")
    return shape, base + start, base + end


def pack(args):
    src = Source(args.source)
    length, = struct.unpack("<Q", src.read(0, 8))
    if not 0 < length <= min(MAX_HEADER, src.size - 8):
        raise ValueError("invalid header length")
    header = json.loads(b"".join(src.read(8 + i, min(CAP, length - i))
                                for i in range(0, length, CAP)))
    shape, blocks, bend = tensor(header, args.tensor + "_blocks", 8 + length, src.size)
    scaleshape, scales, send = tensor(header, args.tensor + "_scales", 8 + length, src.size)
    if (len(shape) != 4 or shape[-1] != 16 or scaleshape != shape[:-1]
            or max(blocks, scales) < min(bend, send)):
        raise ValueError("incompatible MXFP4 pair")
    groups = math.prod(scaleshape[1:])
    count = groups - args.first if args.count is None else args.count
    if not (0 <= args.expert < shape[0] and 0 <= args.first < groups
            and 0 < count <= groups - args.first):
        raise ValueError("invalid expert slice")
    dest = Path(args.output)
    if dest.exists():
        raise ValueError("output already exists")
    staging = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        with (staging / "blocks.bmlx").open("wb") as out, (staging / "index.jsonl").open("w") as idx:
            for i in range(0, count, PER_BLOCK):
                n = min(count - i, PER_BLOCK)
                first = args.first + i
                group = args.expert * groups + first
                payload = src.read(blocks + group * 16, n * 16)
                exponents = src.read(scales + group, n)
                offset = out.tell()
                out.write(HEADER.pack(b"BMLX", 1, n))
                for j, exponent in enumerate(exponents):
                    out.write(payload[16*j:16*j+16])
                    out.write(bytes([exponent]))
                entry = dict(source=args.source, tensor=args.tensor, expert=args.expert,
                             first=first, groups=n, groups_per_row=shape[-2],
                             offset=offset, length=out.tell()-offset)
                idx.write(json.dumps(entry) + "\n")
        staging.rename(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "tensor", "output"):
        parser.add_argument(field)
    parser.add_argument("--expert", required=True, type=int)
    parser.add_argument("--first", default=0, type=int)
    parser.add_argument("--count", type=int)
    try:
        pack(parser.parse_args())
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")
