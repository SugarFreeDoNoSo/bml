"""Prepare portable source-plane fixtures, or run a gated benchmark on one L4."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import time

import numpy as np

from bmlx_cache_control import cache_info, cpu, measure
from check_bmlx_20b_layer import reference_projection
from prepare_bmlx_20b_layer import NORM, PREFIX, ROWS, bf16, inputs, span

SPEC = Path(__file__).resolve().parents[1] / "openspec/changes/pilot-distributed-bmlx"
FIELDS = ["gate_up_proj", "down_proj"]


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(root):
    evidence = json.loads((SPEC / "layer-results.json").read_text())
    with (root / "selected.sparse").open("rb") as file:
        length, = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
        base = length + 8
        def param(name, expert=None):
            return bf16(file, span(header, base, name, expert)).astype("<f4")
        for i, x in enumerate(inputs()):
            x = x.astype("<f4")
            norm = param(NORM)
            router = param(PREFIX+"router.weight").reshape(32, 2880)
            bias = param(PREFIX+"router.bias")
            v = x*norm/np.sqrt(np.mean(x*x)+np.float32(1e-5))
            scores = router@v+bias
            ids = np.argsort(-scores, kind="stable")[:4]
            mix = np.exp(scores[ids]-scores[ids].max())
            mix /= mix.sum()
            case = evidence["examples"][i]
            np.testing.assert_array_equal(ids, case["route"])
            data = dict(x=x, norm=norm, router=router, bias=bias, ids=ids)
            y = x.copy()
            for e, c in zip(ids, mix):
                a = v
                for p, rows in ROWS.items():
                    name = PREFIX+"experts."+p
                    key = f"{e}_{p}_"
                    for field in ("blocks","scales"):
                        offset, size = span(header, base, name+"_"+field, int(e))
                        raw = os.pread(file.fileno(), size, offset)
                        if len(raw) != size:
                            raise ValueError("short source plane")
                        data[key+field] = np.frombuffer(raw, "u1")
                    intercept = param(name+"_bias", int(e))
                    data[key+"bias"] = intercept
                    z = reference_projection(file, header, base, name, int(e), a, rows)+intercept
                    if p == FIELDS[0]:
                        g = np.minimum(z[::2], 7.)
                        a = g*np.exp(-np.logaddexp(0., -1.702*g))*(1.+np.clip(z[1::2], -7., 7.))
                    else:
                        y += c*z
            if hashlib.sha256(y.tobytes()).hexdigest() != case["reference_sha256"]:
                raise ValueError("reference digest mismatch")
            data["expected"] = y
            path = root/f"l4-input-{i}.npz"
            np.savez(path, **data)
            print(sha(path), path.name, flush=True)


def gpu(root, parity_3050=False):
    import torch
    if parity_3050:
        if torch.cuda.device_count() != 1 or "RTX 3050" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() != (8,6):
            raise RuntimeError("one RTX 3050 sm_86 required")
    elif torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L4":
        raise RuntimeError("one NVIDIA L4 required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    hashes = (SPEC / "l4-fixtures.sha256").read_text().splitlines()
    prepared = []
    for i, line in enumerate(hashes):
        path = root/f"l4-input-{i}.npz"
        if sha(path) != line.split()[0]:
            raise ValueError("fixture digest mismatch")
        start = time.perf_counter()
        with np.load(path, allow_pickle=False) as d:
            to_gpu = lambda key: torch.from_numpy(d[key]).cuda()
            host_x = torch.from_numpy(d["x"])
            x = host_x.cuda()
            norm, router, bias = map(to_gpu, ["norm","router","bias"])
            ids = d["ids"].tolist()
            experts = {}
            lut = torch.tensor([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6], device="cuda")
            for e in ids:
                for p in FIELDS:
                    k = f"{e}_{p}_"
                    b = to_gpu(k+"blocks").reshape(-1,16)
                    codes = torch.stack((b & 15, b >> 4), dim=-1).long()
                    scale = to_gpu(k+"scales").int().reshape(-1,1,1)-127
                    experts[e,p] = (torch.ldexp(lut[codes], scale).reshape(-1,2880), to_gpu(k+"bias"))
                    del b, codes, scale
            expected = d["expected"]
        torch.cuda.synchronize()
        load = time.perf_counter()-start
        def layer(events=None,x=x,norm=norm,router=router,bias=bias,experts=experts):
            def project(w,a):
                if events is None:
                    return torch.mv(w,a)
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                value = torch.mv(w,a)
                end.record()
                events.append((begin,end))
                return value
            v = x*norm/torch.sqrt(torch.mean(x*x)+1e-5)
            logits = torch.mv(router,v)+bias
            rank = torch.argsort(logits, descending=True, stable=True)[:4]
            route = rank.tolist()
            mix = torch.softmax(logits[rank],dim=0)
            out = x.clone()
            for slot,e in enumerate(route):
                w,b = experts[e,FIELDS[0]]
                z = project(w,v)+b
                g = z[::2].clamp(max=7)
                a = g*torch.sigmoid(1.702*g)*(1+z[1::2].clamp(-7,7))
                w,b = experts[e,FIELDS[1]]
                out = out+mix[slot]*(project(w,a)+b)
            return route,out
        route, out = layer()
        actual = out.cpu().numpy()
        np.testing.assert_array_equal(route,ids)
        if not np.isfinite(actual).all():
            raise ValueError("nonfinite output")
        for offset in (0,x.cpu().numpy()):
            np.testing.assert_allclose(actual-offset,expected-offset,atol=.001,rtol=.01)
        expanded = sum(w.numel()*w.element_size() for w,_ in experts.values())
        prepared.append((layer,load,route,float(abs(actual-expected).max()),host_x,expanded))
    if len(prepared) != 2:
        raise ValueError("both parity gates required")
    if set(prepared[0][2]) & set(prepared[1][2]):
        raise ValueError('overlapping routes')
    if parity_3050:
        for _,_,route,error,_,_ in prepared:
            print("PASS",route,"max error",error)
        return
    def host_call(layer,host_x):
        def run():
            route,out = layer(x=host_x.cuda())
            return out.cpu()
        return run
    calls = [host_call(entry[0],entry[4]) for entry in prepared]
    print(json.dumps(dict(host_to_host_ns=measure(calls),cache=cache_info(),
            gpu_l2_bytes=getattr(torch.cuda.get_device_properties(0),'L2_cache_size',None))))
    for layer,load,route,error,host_x,expanded in prepared:
        samples = []
        for _ in range(11):
            torch.cuda.synchronize()
            start = time.perf_counter()
            layer()
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        transfers = []
        for _ in range(10):
            start = time.perf_counter_ns()
            device_x = host_x.cuda()
            torch.cuda.synchronize()
            middle = time.perf_counter_ns()
            device_x.cpu()
            transfers.append([middle-start,time.perf_counter_ns()-middle])
        projection_ms = []
        for _ in range(10):
            events = []
            layer(events)
            torch.cuda.synchronize()
            projection_ms.append(sum(a.elapsed_time(b) for a,b in events))
        print(json.dumps(dict(expanded_matrix_bytes=expanded,transfer_control_h2d_d2h_ns=transfers,eight_matvec_device_ms=projection_ms,route=route,max_error=error,load_s=load,resident_s=samples[1:],
            gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
            peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_gpu_reserved=torch.cuda.max_memory_reserved(),
            peak_host_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","gpu","cpu-cache","parity-3050"))
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    {"prepare":prepare,"gpu":gpu,"cpu-cache":cpu,"parity-3050":lambda root: gpu(root,True)}[args.mode](args.root)
