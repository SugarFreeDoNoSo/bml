"""Offline reversible layout experiment, independent of the runtime v1 release."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

if __package__:
    from .s3_artifacts import CHUNK, require, sha
else:
    from s3_artifacts import CHUNK, require, sha


def layout(spans, size, cap, grouped):
    cursor = 0
    for owner, start, end in spans:
        require(owner in (1,2,3) and start == cursor < end <= size and cap > 0, "noncontiguous spans")
        cursor = end
    require(cursor == size, "short span map")
    items = []
    for owner, start, end in sorted(spans) if grouped else spans:
        while start < end:
            if not items or items[-1]["size"] == cap or (grouped and owner != items[-1]["owner"]):
                items.append(dict(owner=0, size=0, scatter=[]))
            part = items[-1]
            n = min(end-start, cap-part["size"])
            part["scatter"].append((start,n))
            part["size"] += n
            part["owner"] |= owner
            start += n
    return items


def chunks(f, scatter):
    for offset, n in scatter:
        f.seek(offset)
        while n:
            data = f.read(min(CHUNK,n))
            require(data, "short source")
            yield data
            n -= len(data)


def rebuild(index, key, folder, root, size):
    require(sha(index) == key, "layout digest")
    doc = json.loads(index)
    require(doc["schema"] == "q4-scatter-experiment-v2" and doc["core"] == root, "version")
    cursor = 0
    for start, n in sorted(x for p in doc["parts"] for x in p["scatter"]):
        require(cursor == start and 0 < n <= size-start, "scatter coverage")
        cursor += n
    require(cursor == size, "partial image")
    with tempfile.TemporaryFile(dir=folder) as out:
        for i, item in enumerate(doc["parts"]):
            h = hashlib.sha256()
            with (folder/str(i)).open("rb") as f:
                for start, n in item["scatter"]:
                    out.seek(start)
                    while n:
                        block = f.read(min(CHUNK,n))
                        require(block, "short object")
                        h.update(block)
                        out.write(block)
                        n -= len(block)
                require(f.tell() == item["size"] and not f.read(1) and h.hexdigest() == item["digest"],
                        "object")
        h = hashlib.sha256()
        for data in chunks(out, [(0,size)]):
            h.update(data)
        require(h.hexdigest() == root, "restored image")


def evaluate(path, root, spans, cap, grouped):
    size = path.stat().st_size
    parts = layout(spans,size,cap,grouped)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=".") as tmp, path.open("rb") as src:
        for i, item in enumerate(parts):
            h = hashlib.sha256()
            with (Path(tmp)/str(i)).open("xb") as dst:
                for data in chunks(src,item["scatter"]):
                    h.update(data)
                    dst.write(data)
                require(dst.tell() == item["size"] <= cap, "object extent")
            item["digest"] = h.hexdigest()
        doc = json.dumps(dict(schema="q4-scatter-experiment-v2", core=root, parts=parts),
                         separators=(",",":")).encode()
        key = sha(doc)
        begin = time.monotonic()
        rebuild(doc,key,Path(tmp),root,size)
        end = time.monotonic()
    return dict(cap=cap, grouped=grouped, objects=len(parts), manifest_bytes=len(doc),
                index=key, write_s=begin-start, restore_s=end-begin, restored=root,
                stage_bytes=[sum(p["size"] for p in parts if p["owner"]&stage) for stage in (1,2)])


if __name__ == "__main__":
    source = Path(sys.argv[1])
    root = (source/"core.sha256").read_text().split()[0]
    entries = [s.split() for s in Path(sys.argv[2]).read_text().splitlines()]
    spans = [(int(m),int(a),int(b)) for m,a,b,_ in entries]
    with Path("geometry.jsonl").open("x") as out:
        for count in (256,128,64):
            for grouped in (False,True):
                result = evaluate(source/"core.bmlx", root, spans, count << 20, grouped)
                print(json.dumps(result), file=out, flush=True)
