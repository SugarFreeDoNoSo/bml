"""Bounded downloads for the pinned DAG layout. No partial public images."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
import time

if __package__:
    from .s3_artifacts import CHUNK, HEX, require
else:
    from s3_artifacts import CHUNK, HEX, require


def restore_parts(s3, bucket, doc, masks, stage, folder, limit, readers, cache=None):
    import fcntl
    require(readers in (1, 2, 4), "reader count")
    size, core = doc["size"], doc["core"]
    hashes = doc["parts"]
    require(len(masks) == len(hashes) == (size+limit-1)//limit and
            all(HEX.fullmatch(h) for h in hashes), "part identities")
    folder = Path(folder)
    if cache:
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
    path = folder/"weights.map"
    jobs = [i for i, mask in enumerate(masks) if mask & stage]
    start = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_SELF)
    with tempfile.NamedTemporaryFile(dir=folder) as image:
        image.truncate(size)

        def get(i):
            offset, digest = i*limit, hashes[i]
            length = min(limit, size-offset)
            timing = dict(index=i, size=length, get=0., hash=0., write=0., hit=False)
            def copy(source, local, save=None):
                h = hashlib.sha256()
                count = 0
                while count < length:
                    stamp = time.monotonic()
                    data = source.read(min(CHUNK, length-count))
                    if not local:
                        timing["get"] += time.monotonic()-stamp
                    require(0 < len(data) <= length-count, "short part")
                    stamp = time.monotonic()
                    h.update(data)
                    timing["hash"] += time.monotonic()-stamp
                    stamp = time.monotonic()
                    require(os.pwrite(image.fileno(), data, offset+count) == len(data), "image write")
                    if save is not None:
                        save.write(data)
                    timing["write"] += time.monotonic()-stamp
                    count += len(data)
                require(not source.read(1) and h.hexdigest() == digest, "part digest")

            def fetch(save=None):
                stamp = time.monotonic()
                obj = s3.get_object(Bucket=bucket, Key=f"q4/graph/{core}/{i}.bmlx")
                timing["get"] += time.monotonic()-stamp
                with closing(obj["Body"]) as src:
                    require(obj["ContentLength"] == length and "ContentRange" not in obj,
                            "part length or unexpected range")
                    copy(src, False, save)
            if not cache:
                fetch()
                return timing
            cached = cache/digest
            with (cache/(digest+".lock")).open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if cached.exists():
                    try:
                        with cached.open("rb") as f:
                            copy(f, True)
                        timing["hit"] = True
                        return timing
                    except ValueError:
                        cached.unlink()
                with tempfile.NamedTemporaryFile(dir=cache) as temp:
                    fetch(temp)
                    temp.flush()
                    os.fsync(temp.fileno())
                    os.chmod(temp.name, 0o400)
                    os.link(temp.name, cached)
            return timing

        with ThreadPoolExecutor(max_workers=readers) as pool:
            details = list(pool.map(get, jobs))
        if stage == 3:
            h = hashlib.sha256()
            image.seek(0)
            for data in iter(lambda: image.read(CHUNK), b""):
                h.update(data)
            require(h.hexdigest() == core, "image digest")
        os.fchmod(image.fileno(), 0o400)
        with tempfile.NamedTemporaryFile(dir=folder) as dag:
            dag.write(doc["dag"].encode())
            dag.flush()
            os.link(image.name, path)
            try:
                os.link(dag.name, folder/"graph.dag")
            except BaseException:
                path.unlink()
                raise
    after = resource.getrusage(resource.RUSAGE_SELF)
    report = dict(readers=readers, wall=time.monotonic()-start, parts=details,
                  minor=after.ru_minflt-before.ru_minflt, major=after.ru_majflt-before.ru_majflt,
                  rss_kib=after.ru_maxrss, active_buffers_max=readers*CHUNK)
    (folder/"graph-io.json").write_text(json.dumps(report))
    print(f"GRAPH_GET stage={stage} parts={len(jobs)} bytes={sum(i['size'] for i in details)} "
          f"seconds={report['wall']:.6f}", flush=True)
    return path


def evict(cache, digest):
    import fcntl
    require(HEX.fullmatch(digest), "cache digest")
    with (Path(cache)/(digest+".lock")).open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (Path(cache)/digest).unlink(missing_ok=True)
