"""Gate full-model BMLX CPU timings on two real positions against an independent FP32 oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

from gptoss_bmlx_cpu import Model, REVISION, Weights
from gptoss_cpu_oracle import ORACLE_REVISION, evaluate


def generate(model, prompt, count):
    cache = [[] for _ in range(24)]
    start = time.perf_counter_ns()
    for position, token in enumerate(prompt):
        logits, cache = model.forward(token, cache, position)
    prefill_ns = time.perf_counter_ns()-start
    generated = []
    positions = []
    start = time.perf_counter_ns()
    for i in range(count):
        token = int(np.argmax(logits))
        generated.append(token)
        positions.append(logits)
        if token in (199999, 200002):
            break
        # Include the complete forward for each emitted non-EOS token, including the last.
        logits, cache = model.forward(token, cache, len(prompt)+i)
    decode_ns = time.perf_counter_ns()-start
    return positions, dict(tokens=generated, prefill_ns=prefill_ns, decode_ns=decode_ns)


def measure(weights_dir, oracle, output):
    from tokenizers import Tokenizer
    if output.exists():
        raise ValueError("output exists")
    tokenizer = weights_dir/"tokenizer.json"
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3":
        raise ValueError("tokenizer digest mismatch")
    prompt = Tokenizer.from_file(str(tokenizer)).encode("Hello", add_special_tokens=False).ids
    weights = Weights(weights_dir)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        model = Model(weights, Path(directory))
        positions, warmup = generate(model, prompt, 2)
        if len(positions) != 2 or any(t in (199999, 200002) for t in warmup["tokens"]):
            raise ValueError("need two non-EOS generation positions")
        # The oracle recomputes the entire prefix, never reading candidate KV or BMLX data.
        reference = evaluate(weights_dir, oracle, prompt + warmup["tokens"][:1])
        checks = []
        for actual, expected in zip(positions, reference[-2:], strict=True):
            np.testing.assert_allclose(actual, expected, atol=.001, rtol=.01)
            if actual.argmax() != expected.argmax():
                raise ValueError("greedy ID differs")
            checks.append(dict(argmax=int(actual.argmax()), elements=len(actual),
                               max_abs_error=float(np.abs(actual-expected).max()),
                               logits_sha256=hashlib.sha256(actual.astype("<f4").tobytes()).hexdigest(),
                               reference_sha256=hashlib.sha256(expected.astype("<f4").tobytes()).hexdigest()))
        packed = len(model.experts)
        samples = []
        for _ in range(3):
            replay, sample = generate(model, prompt, 2)
            for actual, expected in zip(replay, positions, strict=True):
                np.testing.assert_array_equal(actual, expected)
            if len(model.experts) != packed:
                raise ValueError("new weights packed during timed execution")
            samples.append(sample)
    return dict(model_revision=REVISION, oracle_revision=ORACLE_REVISION, model="gpt-oss-20b",
                engine="NumPy CPU, BMLX v1 selected experts", prompt="Hello", prompt_ids=prompt,
                atol=.001, rtol=.01, checks=checks, warmup=warmup, samples=samples,
                aggregate_decode_tps=sum(len(s["tokens"]) for s in samples)*1e9/sum(s["decode_ns"] for s in samples),
                aggregate_prefill_tps=len(prompt)*len(samples)*1e9/sum(s["prefill_ns"] for s in samples),
                peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                arch=platform.machine(), affinity=sorted(os.sched_getaffinity(0)),
                numpy=np.__version__, python=sys.version, openblas_threads=os.getenv("OPENBLAS_NUM_THREADS"),
                source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights_dir", "oracle", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = measure(a.weights_dir, a.oracle, a.output)
    with a.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, allow_nan=False))
