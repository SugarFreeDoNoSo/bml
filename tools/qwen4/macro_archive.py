"""Experimental offline EML archive for the complete Q4_K matrices of BMLX_MACROS."""
import argparse
import hashlib
import json
from pathlib import Path
import time

if __package__:
    from .macro_residual import (BLOCK, HEADER, Q4_K, matrices, pack_frame,
                                 parse_program, program, unpack_frame)
else:
    from macro_residual import (BLOCK, HEADER, Q4_K, matrices, pack_frame,
                                parse_program, program, unpack_frame)

MAGIC = 0x584C4D42
LIMIT = 24576


def pack(source):
    code = program()
    dag = parse_program(code)
    output = bytearray(code)
    for key, kind, count, data in matrices(source):
        row_size = len(data)//count
        rows = (LIMIT-HEADER.size)//row_size
        for first in range(0, count, rows):
            n = min(count-first, rows)
            part = data[first*row_size:(first+n)*row_size]
            tag, body = pack_frame(part, 2, dag)
            output.extend(HEADER.pack(MAGIC, 2, kind, key, Q4_K | (tag << 24),
                                      first, n, len(body)))
            output.extend(body)
    return bytes(output)


def unpack(archive):
    code = program()
    if not archive.startswith(code):
        raise ValueError("unknown predictor")
    dag = parse_program(archive[:len(code)])
    pos = len(code)
    raw = bytearray()
    next_row = 0
    current = None
    seen = set()
    while pos < len(archive):
        if pos+HEADER.size > len(archive):
            raise ValueError("truncated header")
        magic, version, kind, key, typ, first, n, size = HEADER.unpack_from(archive, pos)
        pos += HEADER.size
        tag = typ >> 24
        if (magic != MAGIC or version != 2 or kind > 2 or key >= 10240 or
                tag not in (0, 3) or (typ & 0xffffff) != Q4_K or first != next_row or
                not n or not 0 < size <= LIMIT-HEADER.size or pos+size > len(archive)):
            raise ValueError("invalid frame")
        count = 2048 if kind == 2 else 512
        row_size = BLOCK*(4096//count)
        if n != min(count-first, (LIMIT-HEADER.size)//row_size):
            raise ValueError("bad range")
        if not first:
            if (key, kind) in seen:
                raise ValueError("duplicate matrix")
            current = key, kind
            seen.add(current)
            raw.extend(HEADER.pack(magic, version, kind, key, Q4_K, 0, count, count*row_size))
        if current != (key, kind):
            raise ValueError("mixed matrices")
        raw.extend(unpack_frame(tag, archive[pos:pos+size], n*row_size, dag))
        pos += size
        next_row = (first+n) % count
    if next_row or not seen:
        raise ValueError("missing matrix rows")
    return bytes(raw)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def verify(data):
    start = time.perf_counter()
    archive = pack(data)
    split = time.perf_counter()
    restored = unpack(archive)
    end = time.perf_counter()
    if data != restored:
        raise ValueError("archive mismatch")
    return dict(input_bytes=len(data), archive_bytes=len(archive),
                input_sha256=fingerprint(data), archive_sha256=fingerprint(archive),
                restored_sha256=fingerprint(restored),
                pack_s=round(split-start, 6), unpack_s=round(end-split, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pack", "unpack", "verify"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        print(json.dumps(verify(args.source.read_bytes()), indent=2))
    else:
        if not args.destination:
            parser.error("missing destination")
        fn = pack if args.action == "pack" else unpack
        data = fn(args.source.read_bytes())
        with args.destination.open("xb") as out:
            out.write(data)
