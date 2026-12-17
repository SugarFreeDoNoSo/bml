"""Check process restarts, KV prefix reuse and a worker with blocked GGUF experts."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import generar


def ask(p, history, message, manifest):
    history.append(dict(role="user", text=message))
    request = dict(op="generate", messages=history, max=40)
    p.stdin.write((json.dumps(request) + "\n").encode())
    p.stdin.flush()
    answer = ""
    loaded = False
    reused = -1
    tokens = 0
    while True:
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(p.stderr.read().decode("utf8", "replace"))
        event = json.loads(line)
        kind = event["event"]
        if kind == "error":
            raise RuntimeError(event["message"])
        if kind == "loaded":
            assert event["bank"]["manifest"] == manifest and event["bank"]["seen"] == 0
            assert event["bank"]["tileVisits"] == 0 and event["expertBytes"] == 18119393280
            assert event["kib"] == 32 and event["kernel"] == "avx2"
            loaded = True
        if kind == "prefill":
            reused = event["reused"]
        if kind in ("token", "done"):
            answer += event.pop("text")
            tokens += kind == "token"
            bank = event["bank"]
            assert bank["manifest"] == manifest and 0 < bank["seen"] <= 10240
            assert event["avxRows"] == event["experts"] * 3072 and event["generated"] == tokens
            assert bank["tileVisits"] == (event["experts"] - event["pairs"]) * 56
            assert bank["recordVisits"] == (event["experts"] - event["pairs"]) * 93
            if kind == "done":
                break
    assert loaded == (len(history) == 1) and (reused == 0 if loaded else reused > 0)
    history.append(dict(role="assistant", text=answer))
    event.update(answer=answer, reused=reused, pid=p.pid)
    return event


def test(root, path):
    model = root / "model"
    folder = model / generar.FOLDER
    manifest = generar.inspect(model, folder)

    def inventory():
        return {f.name: (f.stat().st_ino, f.stat().st_mtime_ns, f.stat().st_size) for f in folder.iterdir()}

    before = inventory()
    observations = []
    for binary in [root / "banco/MotorBanco.exe", HERE / "aislar.exe"]:
        with subprocess.Popen([str(binary)], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as worker:
            try:
                assert json.loads(worker.stdout.readline())["event"] == "ready"
                history = []
                a = ask(worker, history, "¿Cuál es la capital de Chile? Responde con una sola palabra.", manifest)
                b = ask(worker, history, "¿En qué continente se encuentra esa ciudad? Una sola frase.", manifest)
                assert "santiago" in a["answer"].casefold()
                assert "améric" in b["answer"].casefold() or "sur" in b["answer"].casefold()
                assert b["bank"]["seen"] >= a["bank"]["seen"]
                worker.stdin.write(b'{"op":"exit"}\n')
                worker.stdin.flush()
                assert worker.wait(timeout=20) == 0
                guard = worker.stderr.read().decode("utf8", "replace").strip()
                assert ("GGUF_GUARD" in guard) == (binary.name == "aislar.exe")
                observations.append(dict(exe=binary.name, guard=guard, first=a, second=b))
                print(binary.name, guard, a["answer"], b["answer"], "reused", b["reused"], flush=True)
            finally:
                if worker.poll() is None:
                    worker.kill()
    for turn in ["first", "second"]:
        a, b = (run[turn] for run in observations)
        assert a["pid"] != b["pid"]
        for key in ("answer", "input", "reused", "avxRows", "generated", "pairs", "experts"):
            assert a[key] == b[key]
        for key in ("seen", "manifest", "tileVisits", "recordVisits"):
            assert a["bank"][key] == b["bank"][key]
    assert before == inventory() and generar.inspect(model, folder) == manifest
    data = dict(filesUnchanged=len(before), observations=observations)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf8")
    print("PASS", len(before), "archivos sin cambios")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=HERE.parents[1])
    parser.add_argument("--salida", type=Path, default=HERE.parent / "series/persistencia.json")
    args = parser.parse_args()
    if not __debug__:
        sys.exit("Ejecutar sin -O para activar los controles.")
    test(args.raiz.resolve(), args.salida.resolve())
