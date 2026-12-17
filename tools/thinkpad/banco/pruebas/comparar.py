"""Balanced, CPU-only Qwen4 runs. Compare each engine in its own process."""
import argparse
import ctypes as ct
from ctypes import wintypes as win
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
TP = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import generar

CONTROL = TP / "ram/comparacion/qwen4-mmap.jsonl"
CASES = {"A": "banco", "B": "bmlx", "C": "llama.cpp"}
ORDERS = ["ABC", "BCA", "CAB", "ACB", "CBA", "BAC"]


class Counters(ct.Structure):
    _fields_ = [("size", win.DWORD), ("faults", win.DWORD), ("peak", ct.c_size_t),
                ("working", ct.c_size_t), ("quotas", ct.c_size_t * 6)]


def counters(proc):
    c = Counters()
    c.size = ct.sizeof(c)
    if not ct.windll.psapi.GetProcessMemoryInfo(win.HANDLE(int(proc._handle)), ct.byref(c), c.size):
        raise ct.WinError()
    return c


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"El motor terminó antes de responder ({proc.poll()})")
    d = json.loads(line)
    if d["event"] == "error":
        raise RuntimeError(d)
    return d


def query(proc, case, ref, forced):
    req = dict(op="generate", max=len(ref["ids"]), custom=case != "C",
               messages=[dict(role="user", text=ref["prompt"])])
    if forced:
        req["replay"] = ref["ids"]
    text, load = "", None
    before = counters(proc)
    t = time.perf_counter()
    proc.stdin.write((json.dumps(req) + "\n").encode())
    proc.stdin.flush()
    while True:
        d = receive(proc)
        if d["event"] == "loaded":
            load = d
        if d["event"] == "token":
            text += d["text"]
        if d["event"] == "done":
            break
    end = time.perf_counter()
    after = counters(proc)
    assert d["inputIds"] == ref["inputIds"] and d["input"] == 65 and d["generated"] == 48
    assert d["teacherForced"] == forced and d["reused"] == 0 and d["mmap"]
    assert not forced or d["ids"] == ref["ids"]
    assert (d["variant"] == "bmlx") == (case != "C")
    assert d["avxRows"] == d["experts"] * 3072 and (d["experts"] > 0) == (case != "C")
    assert ("bank" in d) == (case == "A")
    if case == "A":
        bank = d["bank"]
        assert bank["files"] == 80 and 0 < bank["seen"] <= 10240
        assert bank["tileVisits"] == (d["experts"] - d["pairs"]) * 56
        assert bank["recordVisits"] == (d["experts"] - d["pairs"]) * 93
    d.update(variant=CASES[case], pid=proc.pid, newProcess=bool(load),
             wallMs=round((end - t) * 1000), pageFaults=after.faults - before.faults,
             peakWorkingSet=after.peak, answer=text + d.pop("text"), prompt=ref["prompt"],
             utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return d


def run(root, dest, rounds):
    with CONTROL.open(encoding="utf8") as f:
        ref = json.loads(next(f))
    model = root / "model"
    folder = model / generar.FOLDER
    seal = generar.inspect(model, folder)
    stamps = {p: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in folder.iterdir()}
    rows = []
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "serie.jsonl").open("x", encoding="utf8") as out:
        for rep, order in enumerate(["ABC"] + ORDERS[:rounds]):
            for case in order:
                exe = HERE / ("medir-banco.exe" if case == "A" else "medir-original.exe")
                sha = hashlib.sha256(exe.read_bytes()).hexdigest()
                with subprocess.Popen([str(exe)], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
                    try:
                        assert receive(p)["event"] == "ready"
                        for j in range(2 if rep else 1):
                            row = query(p, case, ref, bool(rep))
                            row.update(rep=rep, order=order, executable=sha)
                            assert row["newProcess"] == (j == 0)
                            if case == "A":
                                assert row["bank"]["manifest"] == seal
                            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                            rows.append(row)
                            print(rep, order, case, "inicio" if j == 0 else "repetición",
                                  round(row["rate"], 3), row["first"], row["elapsed"],
                                  round(row["limit"] / 2**30, 2), row["pageFaults"], flush=True)
                    finally:
                        if p.poll() is None:
                            p.stdin.write(b'{"op":"exit"}\n')
                            p.stdin.flush()
                            try:
                                p.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                p.kill()
                    assert p.returncode == 0
    assert generar.inspect(model, folder) == seal
    assert stamps == {p: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in folder.iterdir()}
    assert rows[0]["predicted"] == rows[1]["predicted"] and rows[0]["answer"] == rows[1]["answer"]
    assert len(rows) == 3 + 6 * rounds
    if len({r["limit"] for r in rows}) != 1:
        print("AVISO: límites de memoria distintos")
    summarize(rows, dest)


def summarize(rows, dest):
    result = []
    for new in (True, False):
        for name in CASES.values():
            group = [r for r in rows if r["teacherForced"] and r["variant"] == name and r["newProcess"] == new]
            assert group
            metrics = ["rate", "first", "elapsed", "wallMs", "pageFaults", "peakWorkingSet", "available"]
            rec = dict(variant=name, newProcess=new, n=len(group))
            rec.update({m: round(statistics.median(r[m] for r in group), 4) for m in metrics})
            rec.update(rateMin=round(min(r["rate"] for r in group), 4),
                       rateMax=round(max(r["rate"] for r in group), 4))
            result.append(rec)
            print(rec, flush=True)
    (dest / "medianas.json").write_text(json.dumps(result, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=TP)
    parser.add_argument("--rondas", type=int, default=6, choices=range(1, 7))
    parser.add_argument("--destino", type=Path, default=HERE.parent / "series" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    opts = parser.parse_args()
    if not __debug__:
        sys.exit("Ejecutar sin -O para activar los controles.")
    run(opts.raiz.resolve(), opts.destino.resolve(), opts.rondas)
