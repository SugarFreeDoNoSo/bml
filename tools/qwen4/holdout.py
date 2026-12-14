"""Reproduce the reserved EML comparison from a sealed four-partition bank."""
import json
from pathlib import Path
import resource
import sys
import time

if __package__:
    from . import macro_residual as macro, macro_archive as archive
    from .s3_artifacts import BUNDLE, HEADER, MAGIC, VERSION, require, validate
else:
    import macro_residual as macro, macro_archive as archive
    from s3_artifacts import BUNDLE, HEADER, MAGIC, VERSION, require, validate


SAMPLE = ((4, 101), (18, 173), (29, 89), (35, 225))


def extract(root, digest):
    manifest = validate((root/"manifest.json").read_bytes(), digest, 4)
    keys = {layer*256+expert for layer, expert in SAMPLE}
    rows = {}
    for item in manifest["shards"][1]:
        with (root/item["file"]).open("rb") as f:
            *header, count, size = HEADER.unpack(f.read(HEADER.size))
            require(header == [MAGIC, VERSION, BUNDLE, 1, 0, 0] and
                    size+HEADER.size == item["bytes"], "bundle metadata")
            for _ in range(count):
                raw = f.read(HEADER.size)
                magic, version, kind, key, typ, first, n, length = HEADER.unpack(raw)
                require((magic, version) == (MAGIC, VERSION) and key % 4 == 1 and
                        kind in range(3) and 0 < length < 1 << 20, "projection header")
                if key in keys:
                    require((key, kind) not in rows and typ == macro.Q4_K and not first and
                            n == (2048 if kind == 2 else 512), "holdout layout")
                    rows[key, kind] = raw+f.read(length)
                else:
                    f.seek(length, 1)
            require(f.tell() == item["bytes"] and not f.read(1), "bundle size")
    require(len(rows) == 3*len(keys), "incomplete sample")
    return b"".join(rows[k] for k in sorted(rows))


def measure(root, digest):
    start = time.perf_counter()
    data = extract(root, digest)
    read = time.perf_counter()-start
    report = macro.analyze(data)
    report["archive"] = archive.verify(data)
    report.update(manifest=digest, read_seek_s=read, read_bytes=len(data),
                  peak_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return report


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
