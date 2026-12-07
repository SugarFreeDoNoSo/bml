"""Verify the complete layer-0 MoE branch on a prepared, pinned sparse checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from bmlx_pack import pack
from bmlx_stage import route, run
from prepare_bmlx_20b_layer import NORM, PREFIX, ROWS, SOURCE, bf16, inputs, normalized, span


def reference_projection(file, header, base, name, expert, x, rows):
    # Decode source planes, independently of the BMLX packer, in 16-row slabs.
    b, _ = span(header, base, name+"_blocks", expert)
    s, _ = span(header, base, name+"_scales", expert)
    out = np.empty(rows, dtype=np.float32)
    for r in range(0, rows, 16):
        n = min(16, rows-r)
        packed = np.frombuffer(os.pread(file.fileno(), n*1440, b+r*1440), "u1").reshape(n,90,16)
        exp = np.frombuffer(os.pread(file.fileno(), n*90, s+r*90), "u1").astype(int)
        code = np.stack((packed % 16, packed // 16), axis=-1)
        m = code % 8
        mag = np.where(m<2, m*.5, np.exp2((m//2).astype(int)-1)*(1+(m%2)*.5))
        w = np.ldexp(np.where(code<8, mag, -mag), exp.reshape(n,90,1,1)-127)
        out[r:r+n] = w.reshape(n,2880).astype("float32") @ x
    return out


def glu(values):
    result = []
    for gate, linear in zip(values[::2], values[1::2]):
        g = min(7., gate)
        e = math.exp(-abs(1.702*g))
        sigmoid = (1. if g >= 0 else e) / (1.+e)
        result.append(g * sigmoid * (1.+max(-7.,min(7.,linear))))
    return result


def check(directory, rust_worker=None):
    manifest = json.loads((directory/"ready.json").read_text())
    if manifest["source"] != SOURCE:
        raise ValueError("unexpected source")
    shard = directory/"selected.sparse"
    with shard.open("rb") as file:
        length, = struct.unpack("<Q", file.read(8))
        if length != 22240:
            raise ValueError("unexpected header")
        header = json.loads(file.read(length))
        base = length+8
        def params(name, expert=None):
            return bf16(file, span(header, base, name, expert))
        norm = params(NORM)
        weights = params(PREFIX+"router.weight").reshape(32,2880)
        bias = params(PREFIX+"router.bias")
        packing_s = 0.
        examples = []
        for idx, x in enumerate(inputs()):
            start = time.perf_counter()
            v = np.asarray(normalized(x, norm)).tolist()
            ids, logits = route(weights, bias, v, 4)
            if ids != manifest["routes"][idx] or not set(ids)<=set(manifest["selected"]):
                raise ValueError("incomplete selected-expert cache")
            coeff = [math.exp(logits[e]-max(logits)) for e in ids]
            coeff = [c/math.fsum(coeff) for c in coeff]
            routing_s = time.perf_counter()-start
            xr = x.astype("float32")
            vr = xr*norm.astype("float32")/np.sqrt(np.mean(xr*xr)+np.float32(1e-5))
            scores = weights.astype("float32")@vr + bias.astype("float32")
            rank = np.argsort(-scores,kind="stable")[:4]
            np.testing.assert_array_equal(ids,rank)
            np.testing.assert_allclose(logits,scores,atol=.001,rtol=.01)
            mix = np.exp(scores[rank]-scores[rank].max())
            mix /= mix.sum()
            y, yr = x.copy(), xr.copy()
            stages = []
            layer_s = routing_s
            for slot,e in enumerate(ids):
                a, ar = v, vr
                for proj,rows in ROWS.items():
                    name = PREFIX+"experts."+proj
                    output = directory/f"expert-{e}-{proj}"
                    if not output.exists():
                        tick = time.perf_counter()
                        pack(SimpleNamespace(source=str(shard),tensor=name,expert=e,first=0,
                                             count=None,output=output))
                        packing_s += time.perf_counter()-tick
                    tick = time.perf_counter()
                    if rust_worker is None:
                        report = run(output,name,e,a,0,rows,4,verify_delivery=True)
                    else:
                        result = subprocess.run([str(rust_worker), str(output), name, str(e), str(rows)],
                                                input=json.dumps(a), capture_output=True, text=True)
                        if result.returncode:
                            raise RuntimeError(result.stderr)
                        report = json.loads(result.stdout)
                    intercept = params(name+"_bias",e)
                    z = [u+float(b) for u,b in zip(report.pop("output"),intercept,strict=True)]
                    if proj == "gate_up_proj":
                        a = glu(z)
                    else:
                        y += coeff[slot]*np.asarray(z)
                    layer_s += time.perf_counter()-tick-report.get("retry_check_ns", 0)*1e-9
                    stages.append(dict(expert=e,projection=proj,**report))
                    zr = reference_projection(file,header,base,name,e,ar,rows) + intercept.astype("float32")
                    if proj == "gate_up_proj":
                        g = np.minimum(zr[::2],7.)
                        ar = g*np.exp(-np.logaddexp(0.,-1.702*g))*(1.+np.clip(zr[1::2],-7.,7.))
                    else:
                        yr += mix[slot]*zr
            if not (np.isfinite(y).all() and np.isfinite(yr).all()):
                raise ValueError("nonfinite output")
            np.testing.assert_allclose(y-x,yr-xr,atol=.001,rtol=.01)
            np.testing.assert_allclose(y,yr,atol=.001,rtol=.01)
            err = abs(y-yr)
            result = dict(input=idx,route=ids,router_error=float(max(abs(scores-logits))),
                          max_abs_error=float(err.max()),rmse=float(np.sqrt(np.mean(err**2))),
                          elements=y.size,layer_s=layer_s,router_s=routing_s,stages=stages,
                          output_sha256=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest(),
                          reference_sha256=hashlib.sha256(yr.astype("<f4").tobytes()).hexdigest())
            if rust_worker is not None:
                result["orchestration_with_benchmark_s"] = result.pop("layer_s")
            examples.append(result)
            print("verified input",idx,"route",ids,"max error",result["max_abs_error"],flush=True)
        evidence = dict(acquisition=manifest,atol=.001,rtol=.01,examples=examples,packing_s=packing_s,
                        checker_process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        filename = "layer-results.json" if rust_worker is None else "rust-projection-results.json"
        (directory/filename).write_text(json.dumps(evidence,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--rust-worker", type=Path)
    args = parser.parse_args()
    check(args.directory, args.rust_worker)
