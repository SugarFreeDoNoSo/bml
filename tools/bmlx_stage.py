"""Local BMLX projection stage. Input JSON is one finite activation vector."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import resource
import time

from bmlx_pack import CAP, HEADER, Source

LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def route(weights, bias, vector, top_k):
    if len(weights) != len(bias) or not 0 < top_k <= len(bias):
        raise ValueError("invalid router dimensions")
    logits = []
    for row, intercept in zip(weights, bias):
        if len(row) != len(vector) or not len(vector):
            raise ValueError("invalid router input width")
        score = math.fsum(a * b for a, b in zip(row, vector)) + intercept
        if not math.isfinite(score):
            raise ValueError("nonfinite router score")
        logits.append(score)
    return sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:top_k], logits


@dataclass(frozen=True)
class Block:
    first: int
    groups: int
    offset: int
    length: int


def plan(entries, first, groups, tensor, expert, width):
    selected = []
    cursor = first
    source = None
    for item in sorted(entries, key=lambda e: e["first"]):
        if item["tensor"] != tensor or item["expert"] != expert:
            continue
        if item.get("groups_per_row", width) != width:
            raise ValueError("activation width disagrees with packed tensor")
        block = Block(*(item[key] for key in ("first", "groups", "offset", "length")))
        if any(type(v) is not int for v in vars(block).values()):
            raise ValueError("invalid integer field")
        if (block.groups < 1 or block.first < 0 or block.offset < 0 or block.length > CAP
                or block.length != HEADER.size + 17 * block.groups):
            raise ValueError("invalid indexed range")
        if block.first >= first + groups or block.first + block.groups <= first:
            continue
        if block.first != cursor or (source is not None and item["source"] != source):
            raise ValueError("inconsistent projection coverage")
        source = item["source"]
        selected.append(block)
        cursor += block.groups
    if cursor != first + groups:
        raise ValueError("incomplete or unaligned projection coverage")
    return selected


def project(data, block, vector):
    if len(data) != block.length or HEADER.unpack_from(data) != (b"BMLX", 1, block.groups):
        raise ValueError("invalid block payload")
    width = len(vector) // 32
    partials = {}
    for group in range(block.groups):
        row, column = divmod(block.first + group, width)
        offset = HEADER.size + 17 * group
        exponent = data[offset + 16]
        if exponent == 255:
            raise ValueError("nonfinite MXFP4 scale")
        dot = 0.
        for j, byte in enumerate(data[offset:offset + 16]):
            i = 32 * column + 2 * j
            dot += vector[i] * LEVELS[byte & 15] + vector[i+1] * LEVELS[byte >> 4]
        partials[row] = partials.get(row, 0.) + math.ldexp(dot, exponent - 127)
    return tuple(partials.items())


def assemble(expected, replies, width, first_row, rows):
    received = {}
    for key, values in replies:
        if key not in expected:
            raise ValueError("unexpected result")
        block = expected[key]
        first = block.first // width
        last = (block.first + block.groups - 1) // width
        if tuple(row for row, _ in values) != tuple(range(first, last+1)):
            raise ValueError("incomplete partition")
        if not all(math.isfinite(v) for _, v in values):
            raise ValueError("nonfinite partial")
        if key in received and received[key] != values:
            raise ValueError("conflicting retry")
        received[key] = values
    if received.keys() != expected.keys():
        raise ValueError("missing partition")
    output = [0.] * rows
    for key in sorted(expected, key=lambda k: expected[k].first):
        for row, value in received[key]:
            output[row-first_row] += value
    if not all(map(math.isfinite, output)):
        raise ValueError("nonfinite projection")
    return output


def run(pack, tensor, expert, vector, first_row, rows, workers, verify_delivery=False, batch_size=None):
    if (not vector or len(vector) % 32 or not all(map(math.isfinite, vector))
            or first_row < 0 or rows < 1 or workers < 1
            or (batch_size is not None and batch_size < 1)):
        raise ValueError("invalid projection")
    start = time.perf_counter_ns()
    index = (pack / "index.jsonl").read_bytes()
    entries = [json.loads(line) for line in index.splitlines()]
    width = len(vector) // 32
    blocks = plan(entries, first_row * width, rows * width, tensor, expert, width)
    stage = hashlib.sha256(index + json.dumps([tensor, expert, vector, first_row, rows]).encode()).digest()
    expected = {(stage, b.first): b for b in blocks}
    source = Source(str(pack / "blocks.bmlx"))

    def invoke(key):
        block = expected[key]
        return key, project(source.read(block.offset, block.length), block, vector)

    keys = list(expected)
    batch_size = batch_size or len(keys)
    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        replies = []
        for offset in range(0, len(keys), batch_size):
            batch = keys[offset:offset + batch_size]
            tick = time.perf_counter_ns()
            futures = [pool.submit(invoke, key) for key in batch]
            replies.extend(f.result() for f in as_completed(futures))
            batches.append(dict(blocks=len(batch), elapsed_ns=time.perf_counter_ns()-tick,
                                serialized_bytes=sum(expected[key].length for key in batch)))
        output = assemble(expected, replies, width, first_row, rows)
    elapsed = time.perf_counter_ns()-start
    delivery = {}
    if verify_delivery:
        retry_start = time.perf_counter_ns()
        first = next(iter(expected))
        replay = assemble(expected, [invoke(first), *reversed(replies)], width, first_row, rows)
        if replay != output:
            raise ValueError("reordered replay changed the projection")
        delivery = dict(retry_bytes=expected[first].length, retry_check_ns=time.perf_counter_ns()-retry_start,
                        max_replay_error=max(abs(a-b) for a,b in zip(replay,output)))
    return dict(output=output, blocks=len(blocks), valid_bytes=rows * width * 17,
                serialized_bytes=sum(b.length for b in blocks), padding_bytes=0, index_bytes=len(index),
                elapsed_ns=elapsed, batches=batches, header_bytes=len(blocks)*HEADER.size, **delivery,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("tensor")
    p.add_argument("activation", type=Path)
    p.add_argument("--expert", type=int, required=True)
    p.add_argument("--rows", type=int, required=True)
    p.add_argument("--first-row", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, help="maximum indexed blocks per dispatch barrier")
    args = p.parse_args()
    print(json.dumps(run(args.pack, args.tensor, args.expert, json.loads(args.activation.read_text()),
                         args.first_row, args.rows, args.workers, batch_size=args.batch_size), allow_nan=False))
