"""Produce a reproducible L1 panel from one verified resident bank, one child at a time."""
import json
import os
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parent
CONTROL = SRC.parents[1]/"openspec/changes/optimize-qwen4-bmlx/evidence/ohio-control.json"
SIZES = (4, 8, 12, 16, 24, 32, 48)
MODES = ("ggml", "avx2", "avx512")


def schedule(modes):
    """Screen all targets. Confirm 16 KiB independently of screen results."""
    tiled = [f"16-{m}-1" for m in modes]
    panel = ["0-base-0", "0-reuse-0", "16-ggml-0", *tiled]
    yield "l1-0-base-0-2-8"
    for lanes in (1, 4):
        for variant in ["0-base-0", *tiled]:
            yield f"l1-{variant}-{lanes}-8"
    for size in SIZES:
        for mode in modes:
            yield f"l1-{size}-{mode}-1-2-8"
    for order in (panel, panel[::-1], panel[2:]+panel[:2]):
        for variant in order:
            yield f"l1-{variant}-2-64"


def available(build):
    modes = [m for m in MODES if all(
        f"L1_TEST dot={m} mixed={mixed} equal=1 sizes=7" in build.splitlines()
        for mixed in (0, 1))]
    if modes[:2] != ["ggml", "avx2"]:
        raise RuntimeError("expected both GGML and AVX2 native parity tests")
    return modes


def fusion_schedule():
    """One warmup per width followed by three order-balanced comparisons."""
    for lanes in (2, 4, 8):
        yield f"fuse-0-base-{lanes}-8"
        panel = ["0-base", f"{lanes}-serial", f"{lanes}-avx2"]
        for offset in range(3):
            for variant in panel[offset:]+panel[:offset]:
                yield f"fuse-{variant}-{lanes}-{128//lanes}"


def main():
    pin = json.loads(CONTROL.read_text())["invariants"]
    build = Path("build.log").read_text()
    modes = available(build)
    if sys.argv[1:] == ["--fusion"]:
        if not all(f"FUSED_TEST mixed={v} sizes=8 equal=1" in build.splitlines() for v in (0, 1)):
            raise RuntimeError("missing fused native parity tests")
        jobs = list(fusion_schedule())
    elif sys.argv[1:]:
        raise SystemExit("usage: l1_bench.py [--fusion]")
    else:
        jobs = list(schedule(modes))
    path = Path("l1.schedule").resolve()
    with path.open("x") as out:
        out.writelines(job+"\n" for job in jobs)
    env = {k: v for k, v in os.environ.items() if not k.startswith("BMLX_")}
    env.update(BMLX_FORK_TEST=str(path), BMLX_SELECT="portable")
    cmd = [sys.executable, SRC/"resident.py", "./bmlx-stage", "model",
           "--budget", "20401094656", "--core", pin["tokenizer_container_sha256"],
           "--bank", pin["expert_bank"], "--dag", pin["dag_sha256"]]
    print("SCHEDULE", len(jobs))
    count = 0
    parent = []
    with Path("resident.err").open("w+") as err, subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=err, text=True) as proc:
        for line in proc.stdout:
            if not line.startswith("REPLICAS "):
                parent.append(line)
                print("STAGE", line.rstrip())
                continue
            fields = dict(s.split("=") for s in line.split()[1:])
            i = int(fields["group"])
            child = Path(f"fork-{i}-0.log")
            record = dict(i=i, job=jobs[i], status=line.strip(),
                          log=child.read_text() if child.is_file() else "")
            print("TRIAL", json.dumps(record, separators=(",", ":")))
            if i == count and fields["ok"] == "1" and record["log"].endswith("COMPLETE\n"):
                count += 1
            else:
                print("FAILED", i)
        if proc.wait() or count != len(jobs):
            err.seek(0)
            print(err.read()[-1500:])
            raise RuntimeError("incomplete benchmark")
    print("PARENT", json.dumps("".join(parent)))


if __name__ == "__main__":
    main()
