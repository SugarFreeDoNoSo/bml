"""Compare one fixed 20b projection via a batched stage or a directly assigned resident worker."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

from bmlx_stage import assemble, plan, project, run

IMAGE = "docker.io/library/python@sha256:23b1477718ab33f0a4ce93553ba085a09ac7ea65171c7f4af028a9aca223ab5d"
TENSOR = "model.layers.0.mlp.experts.gate_up_proj"


def worker(mode, pack):
    start = time.perf_counter_ns()
    index_bytes = preload_bytes = 0
    if mode == "resident":
        index = (pack / "index.jsonl").read_bytes()
        index_bytes = len(index)
        blocks = plan([json.loads(line) for line in index.splitlines()], 0, 1530, TENSOR, 4, 90)
        weights = (pack / "blocks.bmlx").read_bytes()
        preload_bytes = len(weights)
        expected = {b.first: b for b in blocks}
        views = [memoryview(weights)[b.offset:b.offset+b.length] for b in blocks]
    print(json.dumps(dict(preload_ns=time.perf_counter_ns()-start, preload_weight_bytes=preload_bytes,
                          preload_index_bytes=index_bytes)), flush=True)
    for line in sys.stdin:
        vector = json.loads(line)
        if len(vector) != 2880:
            raise ValueError("expected fixed activation width")
        tick = time.perf_counter_ns()
        if mode == "resident":
            replies = ((b.first, project(view, b, vector)) for b, view in zip(blocks, views, strict=True))
            output = assemble(expected, replies, 90, 0, 17)
            payload = metadata = 0
        else:
            stage = run(pack, TENSOR, 4, vector, 0, 17, workers=1, batch_size=2)
            output = stage["output"]
            payload, metadata = stage["serialized_bytes"], stage["index_bytes"]
        print(json.dumps(dict(output=output, worker_ns=time.perf_counter_ns()-tick,
                              weight_read_bytes=payload, index_read_bytes=metadata,
                              peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                         allow_nan=False), flush=True)


def compare(pack):
    import numpy as np
    from check_bmlx_20b_projection import projection_reference

    vector, reference, routing = projection_reference()
    request = (json.dumps(vector.tolist()) + "\n").encode()
    results, processes = {}, {}
    modes = ("batch", "resident")
    with ExitStack() as stack:
        for mode in modes:
            cmd = ["podman", "run", "--rm", "-i", "--network=none", "--read-only", "--cpus=1",
                   "-v", f"{pack.resolve()}:/pack:ro", "-v", f"{Path(__file__).resolve().parent}:/tools:ro",
                   IMAGE, "python", "-B", "/tools/compare_bmlx_containers.py", "/pack", "--worker", mode]
            proc = stack.enter_context(subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE))
            stack.callback(proc.stdin.close)
            processes[mode] = proc
            results[mode] = dict(startup=json.loads(proc.stdout.readline()), samples=[])
        for iteration in range(12):
            for mode in (modes if iteration % 2 == 0 else reversed(modes)):
                proc = processes[mode]
                tick = time.perf_counter_ns()
                proc.stdin.write(request)
                proc.stdin.flush()
                response = proc.stdout.readline()
                wall = time.perf_counter_ns()-tick
                sample = json.loads(response)
                actual = np.asarray(sample.pop("output"))
                if actual.shape != reference.shape or not np.isfinite(actual).all():
                    raise ValueError("invalid projection output")
                np.testing.assert_allclose(actual, reference, atol=.001, rtol=.01)
                if iteration >= 2:
                    results[mode]["samples"].append(dict(**sample, wall_ns=wall, response_bytes=len(response),
                                                        max_abs_error=float(np.max(np.abs(actual-reference)))))
        for mode, proc in processes.items():
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError(f"{mode} worker failed")
            samples = results[mode]["samples"]
            results[mode]["median_wall_ns"] = statistics.median(s["wall_ns"] for s in samples)
            results[mode]["median_worker_ns"] = statistics.median(s["worker_ns"] for s in samples)
    return dict(host=platform.machine(), image=IMAGE, pack_sha256=hashlib.sha256((pack/"blocks.bmlx").read_bytes()).hexdigest(),
                request_bytes=len(request), warmups_per_mode=2, reference_output=reference.tolist(), **routing, modes=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--worker", choices=("batch", "resident"))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.pack)
    else:
        print(json.dumps(compare(args.pack), indent=2, allow_nan=False))
