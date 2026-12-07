"""Check the fixed 17-row pilot projection and router with official 20b byte ranges.

First pack 1530 groups of expert 4, gate_up_proj from layer 0 at SOURCE,
then run: python3 tools/check_bmlx_20b_projection.py PACK_DIRECTORY
Requires numpy; the local stage itself uses only the standard library.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

from bmlx_pack import CAP, Source
from bmlx_stage import route

SOURCE = ("https://huggingface.co/openai/gpt-oss-20b/resolve/"
          "6cee5e81ee83917806bbde320786a8fb61efebee/model-00000-of-00002.safetensors")
PREFIX = "model.layers.0.mlp."
TENSOR = PREFIX + "experts.gate_up_proj"


def projection_reference():
    source = Source(SOURCE)
    length, = struct.unpack("<Q", source.read(0, 8))
    if length != 22240:
        raise ValueError("unexpected pinned shard header")
    header = json.loads(source.read(8, length))

    def read(name, dtype, shape, size, offset=0):
        entry = header[name]
        start, end = entry["data_offsets"]
        if (entry["dtype"] != dtype or entry["shape"] != shape or offset + size > end - start
                or start < 0 or end > source.size - length - 8):
            raise ValueError("unexpected tensor layout")
        def window(i):
            return source.read(8 + length + start + offset + i, min(CAP, size-i))
        with ThreadPoolExecutor(max_workers=3) as pool:
            return b"".join(pool.map(window, range(0, size, CAP)))

    def bf16(raw):
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").astype("float64")

    x = ((np.arange(2880) * 37 % 101) - 50) / 64.
    weight = bf16(read(PREFIX + "router.weight", "BF16", [32, 2880], 32*2880*2)).reshape(32, 2880)
    bias = bf16(read(PREFIX + "router.bias", "BF16", [32], 64))
    logits = weight @ x + bias
    routed, scalar = route(weight, bias, x, 4)
    np.testing.assert_array_equal(routed, np.argsort(-logits, kind="stable")[:4])
    if routed[0] != 4:
        raise AssertionError("projection does not belong to first routed expert")
    np.testing.assert_allclose(scalar, logits, atol=1e-3, rtol=1e-2)
    expert = routed[0]
    raw = read(TENSOR + "_blocks", "U8", [32, 5760, 90, 16], 17*90*16, expert*5760*90*16)
    scales = read(TENSOR + "_scales", "U8", [32, 5760, 90], 17*90, expert*5760*90)
    packed = np.frombuffer(raw, "u1").reshape(17, 90, 16)
    codes = np.stack((packed % 16, packed // 16), axis=-1)
    magnitude = codes % 8
    # Derive E2M1 numerically, independently of the stage's lookup table.
    absolute = np.where(magnitude < 2, magnitude / 2.,
                        np.exp2((magnitude // 2).astype(float)-1) * (1 + (magnitude % 2)/2))
    values = np.where(codes < 8, absolute, -absolute)
    exponents = np.frombuffer(scales, "u1").astype(int).reshape(17, 90, 1, 1) - 127
    reference = np.ldexp(values, exponents).reshape(17, 2880) @ x
    return x, reference, dict(router_top4=routed, max_router_error=max(abs(logits-scalar)),
                              reference_body_bytes=8+length+len(raw)+len(scales)+32*2880*2+64)


def check(pack):
    x, reference, routing = projection_reference()
    with tempfile.TemporaryDirectory() as temp:
        activation = Path(temp) / "activation.json"
        activation.write_text(json.dumps(x.tolist()))
        stage = json.loads(subprocess.check_output([
            sys.executable, str(Path(__file__).with_name("bmlx_stage.py")),
            str(pack), TENSOR, str(activation), "--expert", str(routing["router_top4"][0]), "--rows", "17"]))
    np.testing.assert_allclose(stage["output"], reference, atol=1e-3, rtol=1e-2)
    error = max(abs(reference - stage.pop("output")))
    print(json.dumps(dict(stage=stage, max_projection_error=error, **routing)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    check(p.parse_args().pack)
