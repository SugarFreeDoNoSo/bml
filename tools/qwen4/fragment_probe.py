"""Estimate lossless transport costs on BMLX frames, outside the inference timer."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

HEADER = struct.Struct("<8I")
FREQ = struct.Struct("<16H")
LOW = 1 << 23
BITS = 12
TOTAL = 1 << BITS


def dictionary():
    """One/Magma DAG for the integers 0..15 using emllm structural::add(One, y)."""
    pairs = []

    def magma(x, y):
        if (x, y) not in pairs:
            pairs.append((x, y))
        return pairs.index((x, y)) + 1

    one = 0
    e = magma(one, one)
    zero = magma(one, magma(e, one))
    residue = magma(one, e)
    log_residue = magma(zero, magma(magma(zero, residue), one))
    roots = [zero, one]
    while len(roots) < 16:
        difference = magma(log_residue, magma(roots[-1], one))
        roots.append(magma(one, magma(difference, one)))
    return bytes([len(pairs)] + [v for pair in pairs for v in pair] + roots)


def evaluate(table):
    if not table or len(table) != 1 + 2 * table[0] + 16:
        raise ValueError("DAG size")
    values = [1.]
    for x, y in struct.iter_unpack("BB", table[1:-16]):
        if max(x, y) >= len(values) or values[y] <= 0:
            raise ValueError("DAG dependencies")
        values.append(math.exp(values[x]) - math.log(values[y]))
    roots = [values[i] for i in table[-16:]]
    error = max(abs(v - i) for i, v in enumerate(roots))
    if not all(math.isfinite(v) for v in roots) or error >= .5:
        raise ValueError("non-reversible roots")
    return bytes(round(v) for v in roots), error


def symbols(data):
    for v in data:
        yield v & 15
        yield v >> 4


def encode(data):
    """Byte-renormalized rANS with 16 frequencies and a 32-bit final state."""
    if not data:
        raise ValueError("empty frame")
    counts = Counter(symbols(data))
    freq = [1 + (TOTAL-16)*counts[i]//(2*len(data)) for i in range(16)]
    freq[max(range(16), key=freq.__getitem__)] += TOTAL - sum(freq)
    starts = [sum(freq[:i]) for i in range(16)]
    state, stream = LOW, bytearray()
    for value in reversed(data):
        for x in (value >> 4, value & 15):
            f = freq[x]
            while state >= ((LOW >> BITS) << 8)*f:
                stream.append(state & 255)
                state >>= 8
            state = ((state//f) << BITS) + state % f + starts[x]
    return FREQ.pack(*freq) + struct.pack("<I", state) + stream[::-1]


def decode(payload, length):
    freq = FREQ.unpack_from(payload)
    if min(freq) <= 0 or sum(freq) != TOTAL:
        raise ValueError("frequencies")
    starts = [sum(freq[:i]) for i in range(16)]
    lut = [x for x, f in enumerate(freq) for _ in range(f)]
    state, = struct.unpack_from("<I", payload, FREQ.size)
    pos = FREQ.size + 4
    out = bytearray(length)
    for i in range(2*length):
        slot = state & (TOTAL-1)
        x = lut[slot]
        out[i//2] |= x << ((i % 2)*4)
        state = freq[x]*(state >> BITS) + slot - starts[x]
        while state < LOW:
            if pos == len(payload):
                raise ValueError("truncated stream")
            state = (state << 8) + payload[pos]
            pos += 1
    if state != LOW or pos != len(payload):
        raise ValueError("invalid state")
    return bytes(out)


def analyze(blob):
    table = dictionary()
    roots, error = evaluate(table)
    restore = bytes(roots[v & 15] | (roots[v >> 4] << 4) for v in range(256))
    pos = 0
    sizes = Counter()
    seen = set()
    types = Counter()
    while pos < len(blob):
        h = HEADER.unpack_from(blob, pos)
        magic, ver, kind, key, typ, row, count, size = h
        pos += HEADER.size
        data = blob[pos:pos+size]
        pos += size
        if (magic != 0x584C4D42 or ver != 2 or kind > 2 or key >= 40*256 or row or
                not count or not 0 < size <= 24576-HEADER.size or len(data) != size or
                (key, kind) in seen):
            raise ValueError("sample layout")
        seen.add((key, kind))
        types[str(typ)] += 1
        if data.translate(restore) != data:
            raise ValueError("EML round trip")
        packed = encode(data)
        zipped = zlib.compress(data, 6)
        if decode(packed, size) != data or zlib.decompress(zipped) != data:
            raise ValueError("codec round trip")
        # Keep frame size and codec selector in the existing header (offline model).
        sizes["rans"] += HEADER.size + min(len(packed), size)
        sizes["deflate_zlib"] += HEADER.size + min(len(zipped), size)
        sizes["rans_smaller_frames"] += int(len(packed) < size)
    if not seen:
        raise ValueError("empty sample")
    return dict(frames=len(seen), types=dict(types), sample_sha256=hashlib.sha256(blob).hexdigest(),
                original=len(blob), eml_packed=len(blob)+len(table),
                eml_table_bytes=len(table), eml_nodes=table[0]+1, max_root_error=error,
                eml_rans=sizes["rans"]+len(table), **sizes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.frames.read_bytes()), indent=2))
