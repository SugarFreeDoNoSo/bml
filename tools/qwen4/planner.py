"""Plan fixed cohorts and hand connected expert sockets to a child graph worker."""
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path


def schedule(cases):
    jobs = cases.split(";")
    if not 1 <= len(jobs) <= 32:
        raise ValueError("cohort count")
    rows = []
    for job in jobs:
        first, lanes, steps, chunk, reuse, threads, group = map(int, job.split())
        if not (0 <= first < 5 and 1 <= lanes <= 4 and first+lanes <= 5 and
                1 <= steps <= 2048 and 1 <= chunk <= 32 and 1 <= threads <= 16 and
                0 <= group <= reuse <= 1):
            raise ValueError("invalid cohort")
        rows.append(f"{first} {lanes} {steps} {chunk} {reuse} {threads} {group}")
    return ";".join(rows)


def launch(plan, cases, command, address=("", 19482)):
    nodes, digest = plan["workers"], plan["manifest"]
    if (plan["format"] != "BMLXQ4G1" or type(nodes) is not int or nodes not in (4, 16)
            or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("invalid deployment plan")
    env = dict(os.environ, BMLX_S3_MANIFEST_SHA256=digest, BMLX_CASES=schedule(cases))
    if os.environ.get("BMLX_S3_MANIFEST_SHA256", digest) != digest:
        raise ValueError("conflicting bank ID")
    codec = 1
    if "BMLX_Q8_INPUT" in env:
        if any(row.split()[-1] != "1" for row in env["BMLX_CASES"].split(";")):
            raise ValueError("Q8_K requires grouped requests")
        codec |= 256
    env.pop("BMLX_PRELOAD_START", None)
    workers = []
    with ExitStack() as pool:
        with socket.create_server(address, backlog=nodes) as listener:
            print("LISTEN", listener.getsockname()[1], flush=True)
            deadline = time.monotonic()+240
            fds = []
            for slot in range(nodes):
                listener.settimeout(max(0, deadline-time.monotonic()))
                conn = pool.enter_context(listener.accept()[0])
                conn.settimeout(10)
                conn.sendall(struct.pack("<8I", 0x584C4D42, 2, 3, slot, codec, 0, nodes, 0))
                workers.append(conn)
                conn.setblocking(True)
                fds.append(conn.fileno())
                print("JOIN", slot, flush=True)
        if os.environ.get("BMLX_PRELOAD") == "1":
            env["BMLX_PRELOAD_START"] = str(time.monotonic())
            for conn in workers:
                conn.settimeout(10)
                conn.sendall(digest.encode("ascii"))
                conn.setblocking(True)
        child = subprocess.Popen([*command, *map(str, fds)], env=env, pass_fds=fds)
    # No listening or worker descriptors remain here during generation.
    with child:
        return child.wait()


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("usage: planner.py plan.json [launcher ...] bmlx-graph core.bmlx")
    sys.exit(launch(json.loads(Path(sys.argv[1]).read_text()), os.environ["BMLX_CASES"], sys.argv[2:]))
