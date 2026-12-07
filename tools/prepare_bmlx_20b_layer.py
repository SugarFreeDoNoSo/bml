"""Acquire only layer-0 ranges required by two deterministic routed activations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import time
from urllib.error import HTTPError, URLError

import numpy as np

from bmlx_pack import MAX_SOURCE_WINDOW, Source
from bmlx_stage import route
from check_bmlx_20b_projection import PREFIX, SOURCE

NORM = "model.layers.0.post_attention_layernorm.weight"
ROWS = {"gate_up_proj": 5760, "down_proj": 2880}


def inputs():
    i = np.arange(2880)
    return [((i * multiplier % 101) - 50) / 64. for multiplier in (37, 19)]


def normalized(x, weight):
    inv = 1 / math.sqrt(math.fsum(v*v for v in x) / len(x) + 1e-5)
    return [v * inv * w for v, w in zip(x, weight)]


def span(header, base, name, expert=None):
    entry = header[name]
    shape = entry["shape"]
    width = {"BF16": 2, "U8": 1}[entry["dtype"]]
    start, end = entry["data_offsets"]
    if end-start != width * math.prod(shape):
        raise ValueError("invalid source shape")
    if expert is None:
        return base+start, end-start
    if not 0 <= expert < shape[0]:
        raise ValueError("invalid expert")
    stride = (end-start) // shape[0]
    return base+start+expert*stride, stride


def bf16(file, region):
    offset, size = region
    raw = os.pread(file.fileno(), size, offset)
    if len(raw) != size:
        raise ValueError("short BF16 input")
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").astype(float)


def prepare(directory):
    start = time.perf_counter()
    directory.mkdir()
    remote = Source(SOURCE)
    def read(offset, size):
        for attempt in range(4):
            try:
                return remote.read(offset, size, limit=MAX_SOURCE_WINDOW)
            except (URLError, TimeoutError) as err:
                if (isinstance(err, HTTPError) and err.code not in (429, 500, 502, 503, 504)) or attempt == 3:
                    raise
                time.sleep(2**attempt)

    prefix = read(0, 8)
    length, = struct.unpack("<Q", prefix)
    if length != 22240:
        raise ValueError("unexpected pinned header length")
    raw = read(8, length)
    header = json.loads(raw)
    base = 8+length
    total = base
    calls = 2
    shard = directory / "selected.sparse"
    with shard.open("xb+") as file:
        file.write(prefix+raw)
        file.truncate(remote.size)
        file.flush()

        def acquire(regions):
            nonlocal total, calls
            windows = [(offset+i, min(MAX_SOURCE_WINDOW, size-i)) for offset, size in regions
                       for i in range(0, size, MAX_SOURCE_WINDOW)]
            def fetch(window):
                offset, size = window
                data = read(offset, size)
                if os.pwrite(file.fileno(), data, offset) != size:
                    raise IOError("short cache write")
            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(fetch, windows))
            total += sum(size for _, size in windows)
            calls += len(windows)

        names = [NORM, PREFIX+"router.weight", PREFIX+"router.bias"]
        regions = [span(header, base, n) for n in names]
        acquire(regions)
        norm, weight, bias = [bf16(file, region) for region in regions]
        routes = [route(weight.reshape(32, 2880), bias, normalized(x, norm), 4)[0] for x in inputs()]
        selected = sorted(set().union(*routes))
        print("selected", routes, flush=True)
        for expert in selected:
            regions = [span(header, base, PREFIX+"experts."+proj+suffix, expert)
                       for proj in ROWS for suffix in ("_blocks", "_scales", "_bias")]
            acquire(regions)
            print("cached expert", expert, flush=True)
    manifest = dict(source=SOURCE, selected=selected, routes=routes, successful_body_bytes=total,
                    successful_ranges=calls, window_limit=MAX_SOURCE_WINDOW, acquisition_s=time.perf_counter()-start)
    (directory / "ready.json").write_text(json.dumps(manifest))
    print(json.dumps(manifest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    prepare(p.parse_args().directory)
