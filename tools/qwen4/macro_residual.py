"""Reversible offline Q4_K macro predictor. Never replaces the inference weights."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import time

if __package__:
    from .fragment_probe import HEADER, decode, encode
else:
    from fragment_probe import HEADER, decode, encode

BLOCK = 144
Q4_K = 12
PARAMS = 5  # One, dmin, min, d, scale


def program():
    """Compile exp(log(dmin)+log(min)-log(d)-log(scale)) into One/Magma."""
    ops = []

    def m(x, y):
        if (x, y) not in ops:
            ops.append((x, y))
        return PARAMS + ops.index((x, y))

    one = 0

    def exp(x):
        return m(x, one)

    zero = m(one, exp(exp(one)))

    def log(x):
        return m(zero, exp(m(zero, x)))

    def add(x, y):
        # Structural addition from emllm. The positive residue is exp(x)-x.
        return m(x, exp(m(log(m(x, exp(x))), exp(y))))

    numerator = add(log(1), log(2))
    denominator = add(log(3), log(4))
    neg = m(zero, exp(add(one, denominator)))
    output = exp(add(numerator, neg))
    return bytes([len(ops), output] + [v for pair in ops for v in pair])


def parse_program(blob):
    if len(blob) < 2 or len(blob) != 2+2*blob[0] or blob[1] >= PARAMS+blob[0]:
        raise ValueError("invalid program")
    ops = tuple(struct.iter_unpack("BB", blob[2:]))
    if any(max(pair) >= PARAMS+i for i, pair in enumerate(ops)):
        raise ValueError("forward reference")
    return ops, blob[1]


def evaluate(dag, dmin, minimum, d, scale):
    if not all(math.isfinite(x) and x >= 0 for x in (dmin, minimum, d, scale)):
        raise ValueError("invalid metadata")
    if not dmin or not minimum or not d or not scale:
        return 0.
    ops, root = dag
    values = [1., dmin, minimum, d, scale]
    for x, y in ops:
        values.append(math.exp(values[x]) - math.log(values[y]))
    return values[root]


def centers(meta, dag):
    """Predict a nibble for each consecutive group of 32 weights."""
    d, dmin = struct.unpack_from("<ee", meta)
    q = meta[4:16]
    out = []
    for j in range(8):
        if j < 4:
            scale, minimum = q[j] & 63, q[j+4] & 63
        else:
            scale = (q[j+4] & 15) | ((q[j-4] >> 6) << 4)
            minimum = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
        if dag is None:
            pred = dmin*minimum/(d*scale) if d and scale else 0.
        else:
            pred = evaluate(dag, dmin, minimum, d, scale)
        # Near half ties use a common decimal grid before rounding up.
        out.append(max(0, min(15, math.floor(round(pred, 8)+.5))))
    return out


def transform(codes, metadata, dag, inverse=False):
    if len(metadata) % 16 or len(codes) != 8*len(metadata):
        raise ValueError("Q4_K plane lengths")
    result = bytearray()
    for i in range(0, len(metadata), 16):
        pred = centers(metadata[i:i+16], dag)
        for j in range(4):
            lo, hi = pred[2*j:2*j+2]
            if inverse:
                lo, hi = -lo, -hi
            offset = 8*i + j*32
            result.extend(codes[offset:offset+32].translate(TABLE[lo % 16, hi % 16]))
    return bytes(result)


TABLE = {(lo, hi): bytes(((x-lo) & 15) | ((((x >> 4)-hi) & 15) << 4) for x in range(256))
         for lo in range(16) for hi in range(16)}


def split(data):
    if not data or len(data) % BLOCK:
        raise ValueError("partial Q4_K block")
    return (b"".join(data[i:i+16] for i in range(0, len(data), BLOCK)),
            b"".join(data[i+16:i+BLOCK] for i in range(0, len(data), BLOCK)))


def join(meta, codes):
    return b"".join(meta[i:i+16]+codes[8*i:8*i+128] for i in range(0, len(meta), 16))


def pack_frame(data, mode, dag):
    if mode == 0:
        encoded = encode(data)
    else:
        meta, codes = split(data)
        if mode == 2:
            codes = transform(codes, meta, dag)
        encoded = meta + encode(codes)
    # Reserve high type bits in the simulated header. A raw frame always fits.
    return (mode+1, encoded) if len(encoded) < len(data) else (0, data)


def unpack_frame(mode, payload, size, dag):
    if mode == 0:
        if len(payload) != size:
            raise ValueError("raw size")
        return payload
    if mode == 1:
        return decode(payload, size)
    if mode not in (2, 3) or size % BLOCK:
        raise ValueError("codec")
    n = (size//BLOCK)*16
    meta = payload[:n]
    codes = decode(payload[n:], size-n)
    if mode == 3:
        codes = transform(codes, meta, dag, inverse=True)
    return join(meta, codes)


def matrices(blob):
    pos = 0
    seen = set()
    while pos < len(blob):
        h = HEADER.unpack_from(blob, pos)
        magic, version, kind, key, typ, row, count, size = h
        pos += HEADER.size
        if (magic != 0x584C4D42 or version != 2 or kind > 2 or key >= 10240 or
                typ != Q4_K or row or count != (2048 if kind == 2 else 512) or
                size != 4096*BLOCK or pos+size > len(blob) or (key, kind) in seen):
            raise ValueError("macro layout")
        seen.add((key, kind))
        yield key, kind, count, blob[pos:pos+size]
        pos += size
    if not seen:
        raise ValueError("missing macros")


def analyze(blob):
    code = program()
    dag = parse_program(code)
    totals = Counter()
    timing = Counter()
    rows = []
    for key, kind, count, data in matrices(blob):
        size = len(data)//count
        stride = ((24576-HEADER.size)//size)*size
        stats = Counter()
        for i in range(0, len(data), stride):
            raw = data[i:i+stride]
            meta, codes = split(raw)
            stats["raw"] += HEADER.size+len(raw)
            stats["frames"] += 1
            # All four variants share the original frame boundaries.
            for method, mode, runtime in (("rans", 0, None), ("split", 1, None),
                                          ("ratio", 2, None), ("eml", 2, dag)):
                start = time.perf_counter()
                tag, packed = pack_frame(raw, mode, runtime)
                elapsed = time.perf_counter()
                restored = unpack_frame(tag, packed, len(raw), runtime)
                timing[method+"_decode_s"] += time.perf_counter()-elapsed
                timing[method+"_encode_s"] += elapsed-start
                if restored != raw or len(packed)+HEADER.size > 24576:
                    raise ValueError("byte mismatch")
                stats[method] += HEADER.size + len(packed)
                if method == "ratio":
                    control = (tag, packed)
                if method == "eml":
                    stats["different_payloads"] += int((tag, packed) != control)
                    stats["fallback_frames"] += int(tag == 0)
        ctr = dict(layer=key//256, expert=key%256, projection=kind, **stats)
        rows.append(ctr)
        totals.update(stats)
    totals["eml_with_program"] = totals["eml"] + len(code)
    return dict(sample_sha256=hashlib.sha256(blob).hexdigest(), matrices=rows,
                program_hex=code.hex(), program_bytes=len(code), magma_ops=code[0],
                weights=len(rows)*1048576, bytes_and_counts=dict(totals),
                timings={k: round(v, 6) for k, v in timing.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("matrices", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.matrices.read_bytes()), indent=2, allow_nan=False))
