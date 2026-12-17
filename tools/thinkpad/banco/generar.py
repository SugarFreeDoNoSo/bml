"""Compile one persistent BMLX bank locally, or verify/reuse the sealed result."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qwen4"))
import s3_artifacts as native  # local wire format + seal only, no S3 client


FOLDER = "Qwen4-35B-A3B-BMLX-L1-32"
SCHEMA = "thinkpad-qwen4-l1-v1"
INPUTS = [(line.split()[1], line.split()[0]) for line in native.MODEL.read_text().splitlines()]
BUNDLES = [f"w{i % 16}-{i // 16}.bmlx" for i in range(80)]
BUNDLE_BYTES = 32 + 128 * (3 * 589824 + 93 * 32)
PLAN_BYTES = 48 + 93 * 20 + 10240 * 16
TOTAL = BUNDLE_BYTES * len(BUNDLES)
require = native.require


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stamp(path):
    s = path.stat()
    return dict(name=path.name, bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def sources(model, full):
    stamps = []
    for name, expected in INPUTS:
        path = model / name
        item = stamp(path)
        if full:
            print(f"SHA256 {name}", flush=True)
            require(digest(path) == expected and stamp(path) == item, f"GGUF modificado: {name}")
        stamps.append(dict(**item, sha256=expected))
    return stamps


def inspect(model, folder, full=False):
    raw = (folder / "bank.json").read_bytes()
    require((folder / "bank.sha256").read_text("ascii").strip() == native.sha(raw), "bank.json")
    bank = json.loads(raw)
    require(bank["schema"] == SCHEMA and bank["sources"] == sources(model, full), "GGUF / versión")
    require((folder / "plan.l1").stat().st_size == PLAN_BYTES
            and digest(folder / "plan.l1") == bank["plan"], "plan.l1")
    manifest = native.validate((folder / "manifest.json").read_bytes(), bank["manifest"], 16)
    parts = {item["file"]: item for shard in manifest["shards"] for item in shard}
    require(set(parts) == set(BUNDLES) == {p.name for p in folder.glob("*.bmlx")}, "inventario")
    require(len(bank["bundles"]) == len(BUNDLES), "inventario de archivos")
    for name, item in zip(BUNDLES, bank["bundles"]):
        path = folder / name
        require(stamp(path) == item and item["bytes"] == parts[name]["bytes"] == BUNDLE_BYTES, name)
        if full:
            require(digest(path) == parts[name]["sha256"], f"SHA256: {name}")
    return bank["manifest"]


def generate(root, full=False):
    model = root / "model"
    final = model / FOLDER
    if final.exists():
        identity = inspect(model, final, full)
        print(f"{'VERIFIED' if full else 'REUSED'} manifest={identity} compiled=0")
        return final
    require(not full, "No hay banco instalado para verificar.")
    binary = HERE / "bmlx-compile-win.exe"
    require(binary.is_file(), "Ejecuta banco/compilar.ps1 primero.")
    require(shutil.disk_usage(model).free > TOTAL + (2 << 30), "Faltan 16,91 GiB más 2 GiB de margen.")
    before = sources(model, True)
    stage = Path(tempfile.mkdtemp(prefix=f".{FOLDER}.building-", dir=model))
    try:
        subprocess.run([str(binary), str(stage.relative_to(root)),
                        *(str(Path("model") / name) for name, _ in INPUTS)], cwd=root, check=True)
        require(sources(model, False) == before, "Los GGUF cambiaron durante la compilación.")
        manifest = native.seal(stage, 16)
        doc = dict(schema=SCHEMA, manifest=manifest, sources=before,
                   plan=digest(stage / "plan.l1"), bundles=[stamp(stage / f) for f in BUNDLES])
        raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
        (stage / "bank.json").write_bytes(raw)
        (stage / "bank.sha256").write_text(native.sha(raw) + "\n", "ascii")
        require(inspect(model, stage) == manifest, "error de sellado")
        stage.rename(final)  # same volume, never publish a partial bank
    finally:
        if (stage.exists() and stage.resolve().parent == model.resolve()
                and stage.name.startswith(f".{FOLDER}.building-") and not stage.is_symlink()):
            shutil.rmtree(stage)
    print(f"INSTALLED {final} bundle_bytes={TOTAL} compiled=1")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raiz", type=Path, default=HERE.parent, help="Directorio que contiene model/")
    parser.add_argument("--verificar", action="store_true", help="Comprueba todos los SHA-256 sin compilar.")
    opts = parser.parse_args()
    start = time.monotonic()
    try:
        generate(opts.raiz.resolve(), opts.verificar)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        sys.exit(f"Banco sin publicar o incompatible: {error}")
    print(f"elapsed={time.monotonic()-start:.3f}s")
