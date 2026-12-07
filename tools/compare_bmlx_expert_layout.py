"""Prepare a contiguous layer-0 expert object and compare local read boundaries."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from bmlx_pack import CAP, HEADER, pack
from bmlx_stage import Block, project, route
from check_bmlx_20b_layer import glu
from prepare_bmlx_20b_layer import NORM, PREFIX, ROWS, SOURCE, inputs, normalized, span

EVIDENCE = Path(__file__).resolve().parents[1] / "openspec/changes/pilot-distributed-bmlx/layer-results.json"


class Reader:
    def __init__(self, file):
        self.fd = file.fileno()
        self.calls = self.size = self.largest = self.read_ns = 0

    def read(self, offset, size):
        start_ns = time.perf_counter_ns()
        data = os.pread(self.fd, size, offset)
        self.read_ns += time.perf_counter_ns() - start_ns
        if len(data) != size:
            raise ValueError("short local range")
        self.calls += 1
        self.size += len(data)
        self.largest = max(self.largest, len(data))
        return memoryview(data)


def metadata(reader):
    n, = struct.unpack("<Q", reader.read(0, 8))
    if n != 22240:
        raise ValueError("unexpected pinned header")
    return json.loads(bytes(reader.read(8, n))), 8+n


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").astype(float)


def prepare(root):
    ready = json.loads((root/"ready.json").read_text())
    if ready["source"] != SOURCE:
        raise ValueError("unexpected checkpoint")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)/"layout"
        stage.mkdir()
        catalog = {}
        with (root/"selected.sparse").open("rb") as src, (stage/"weights").open("wb") as dest:
            reader = Reader(src)
            header, base = metadata(reader)
            for expert in ready["selected"]:
                items = {}
                catalog[expert] = items
                for proj, rows in ROWS.items():
                    tensor = PREFIX+"experts."+proj
                    old = root/f"expert-{expert}-{proj}"
                    if not old.exists():
                        pack(SimpleNamespace(source=str(root/"selected.sparse"), tensor=tensor,
                                             expert=expert, first=0, count=None, output=old))
                    offset = dest.tell()
                    digest = hashlib.sha256()
                    groups = []
                    first = 0
                    with (old/"blocks.bmlx").open("rb") as f:
                        for line in (old/"index.jsonl").read_text().splitlines():
                            e = json.loads(line)
                            if (e["offset"] != f.tell() or e["length"] > CAP or e["expert"] != expert
                                    or e["tensor"] != tensor or e["first"] != first):
                                raise ValueError("inconsistent source index")
                            data = f.read(e["length"])
                            n = e["groups"]
                            if len(data) != 12+17*n or HEADER.unpack_from(data) != (b"BMLX", 1, n):
                                raise ValueError("bad source record")
                            dest.write(data)
                            digest.update(data)
                            groups.append(n)
                            first += n
                        if f.read(1) or first != rows*90:
                            raise ValueError("incomplete projection")
                    bias = reader.read(*span(header, base, tensor+"_bias", expert))
                    dest.write(bias)
                    digest.update(bias)
                    items[proj] = dict(offset=offset, groups=groups, size=dest.tell()-offset,
                                       sha256=digest.hexdigest())
        (stage/"index.json").write_text(json.dumps(catalog,separators=(",",":")))
        stage.rename(root/"layout")


def load_expert(reader, desc, mode):
    start = desc["gate_up_proj"]["offset"]
    size = sum(p["size"] for p in desc.values())
    whole = reader.read(start,size) if mode=="expert" else None
    projections = {}
    for proj, rows in ROWS.items():
        p = desc[proj]
        groups = p["groups"]
        offset = p["offset"]
        pos = first = 0
        records = []
        digest = hashlib.sha256()
        for i in range(0,len(groups),8):
            ns = groups[i:i+8]
            last = i+len(ns)==len(groups)
            length = sum(12+17*n for n in ns) + (2*rows if last else 0)
            if length>8*CAP:
                raise ValueError("batch too large")
            lo = offset+pos-start
            buf = whole[lo:lo+length] if whole is not None else reader.read(offset+pos,length)
            digest.update(buf)
            cursor = 0
            for n in ns:
                record_size = 12+17*n
                records.append((Block(first,n,0,record_size),buf[cursor:cursor+record_size]))
                cursor += record_size
                first += n
            if last:
                bias = bf16(buf[cursor:])
            pos += length
        if pos!=p["size"] or digest.hexdigest()!=p["sha256"]:
            raise ValueError("selected projection bytes changed")
        projections[proj] = (records,bias)
    return projections


def routing(x,norm,w,bias):
    v = list(map(float,normalized(x,norm)))
    ids, scores = route(w,bias,v,4)
    raw = [math.exp(scores[e]-max(scores)) for e in ids]
    return v,ids,[q/math.fsum(raw) for q in raw]


def resident_layer(x,norm,w,bias,resident):
    v,selected,coeff=routing(x,norm,w,bias)
    y=x.copy()
    for e,c in zip(selected,coeff,strict=True):
        a=v
        for proj,rows in ROWS.items():
            records,intercept=resident[e][proj]
            output=[0.]*rows
            for block,data in records:
                for row,value in project(data,block,a):
                    output[row]+=value
            z=[u+float(b) for u,b in zip(output,intercept,strict=True)]
            if proj=="gate_up_proj":
                a=glu(z)
            else:
                y+=c*np.asarray(z)
    return y


def bench(root,mode,index):
    start = time.perf_counter()
    x=inputs()[index]
    with (root/"selected.sparse").open("rb") as f:
        shared=Reader(f)
        h, base=metadata(shared)
        norm,w,bias=[bf16(shared.read(*span(h,base,name))) for name in
                     (NORM,PREFIX+"router.weight",PREFIX+"router.bias")]
        w=w.reshape(32,2880)
    _,ids,_=routing(x,norm,w,bias)
    with (root/"layout/index.json").open("rb") as f:
        ir=Reader(f)
        catalog=json.loads(bytes(ir.read(0,os.fstat(f.fileno()).st_size)))
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    before=time.perf_counter()
    with (root/"layout/weights").open("rb") as f:
        weights=Reader(f)
        resident={e:load_expert(weights,catalog[str(e)],mode) for e in ids}
    end=time.perf_counter()
    rss_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    expected=json.loads(EVIDENCE.read_text())["examples"][index]
    if ids!=expected["route"]:
        raise ValueError("route mismatch")
    elapsed=[]
    for _ in range(2):
        tick=time.perf_counter()
        y = resident_layer(x,norm,w,bias,resident)
        elapsed.append(time.perf_counter()-tick)
        digest=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest()
        if digest!=expected["output_sha256"]:
            raise ValueError("output differs from verified reference run")
    useful=sum(sum(catalog[str(e)][p]["groups"])*17+2*rows for e in ids for p,rows in ROWS.items())
    headers=sum(len(catalog[str(e)][p]["groups"])*12 for e in ids for p in ROWS)
    if weights.size!=useful+headers:
        raise ValueError("unexpected expert overread")
    print(json.dumps(dict(input=index,mode=mode,route=ids,output_sha256=digest,expert_reads=weights.calls,
                          expert_bytes=weights.size,useful_bytes=useful,header_bytes=headers,
                          overread_bytes=weights.size-useful-headers,largest_read=weights.largest,
                          shared_reads=shared.calls,shared_bytes=shared.size,index_reads=ir.calls,index_bytes=ir.size,
                          init_s=end-start,expert_load_and_verify_s=end-before,expert_pread_ns=weights.read_ns,
                          rss_before_experts_kib=rss_before,rss_loaded_kib=rss_loaded,resident_s=elapsed,
                          resident_weight_reads=0,process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=["prepare","batch","expert"])
    p.add_argument("--input",type=int,choices=[0,1],default=0)
    a=p.parse_args()
    if a.mode=="prepare":
        prepare(a.root)
    else:
        bench(a.root,a.mode,a.input)
