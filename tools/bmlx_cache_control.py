"""Common synchronous host-input to host-output cache control."""
import hashlib
import json
from pathlib import Path
import time
from compare_bmlx_expert_layout import (
    EVIDENCE, NORM, PREFIX, Reader, bf16, inputs, load_expert, metadata, resident_layer, span,
)


def cache_info():
    result = []
    for d in sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index*")):
        result.append({k:(d/k).read_text().strip() for k in ("level","type","size","shared_cpu_list")})
    cpuinfo = Path('/proc/cpuinfo').read_text().split('\n\n')[0].splitlines()
    return dict(sysfs=result,proc_cpuinfo=[line for line in cpuinfo if line.startswith(('model name','cache size'))])


def schedules():
    return {"A":[0]*12,"B":[1]*12,"AB":[0,1]*6}


def measure(calls):
    report = {}
    for name, sequence in schedules().items():
        samples = []
        for n, i in enumerate(sequence):
            start = time.perf_counter_ns()
            calls[i]()
            elapsed = time.perf_counter_ns()-start
            if n >= 2:
                samples.append(elapsed)
        report[name] = samples
    return report


def cpu(root):
    start = time.perf_counter()
    catalog = json.loads((root/"layout/index.json").read_text())
    cases = json.loads(EVIDENCE.read_text())["examples"]
    routes = [c["route"] for c in cases]
    if set(routes[0]) & set(routes[1]):
        raise ValueError("cache control requires disjoint routes")
    with (root/"selected.sparse").open("rb") as f:
        src = Reader(f)
        h,base = metadata(src)
        norm,w,bias = [bf16(src.read(*span(h,base,name))) for name in
                       (NORM,PREFIX+"router.weight",PREFIX+"router.bias")]
    w = w.reshape(32,2880)
    resident = {}
    sizes = []
    with (root/"layout/weights").open("rb") as f:
        reader = Reader(f)
        for ids in routes:
            before = reader.size
            for e in ids:
                resident[e] = load_expert(reader,catalog[str(e)],"expert")
            sizes.append(reader.size-before)
    load = time.perf_counter()-start
    calls = [lambda x=x: resident_layer(x,norm,w,bias,resident) for x in inputs()]
    for call,case in zip(calls,cases,strict=True):
        if hashlib.sha256(call().astype("<f8").tobytes()).hexdigest()!=case["output_sha256"]:
            raise ValueError("CPU resident parity failure")
    print(json.dumps(dict(backend="Python BMLX fallback",cache=cache_info(),load_s=load,
                          packed_bytes=sizes,wall_ns=measure(calls))))
