"""Read-only Ohio cold-start diagnostic. Each trial gets a new sparse image."""
import json
import mmap
import os
from pathlib import Path
import resource
import tempfile
import time

if __package__:
    from . import s3_graph
else:
    import s3_graph


def trial(s3, bucket, release, stage, readers, work):
    with tempfile.TemporaryDirectory(dir=work) as td:
        root = Path(td)
        path = s3_graph.restore(s3, bucket, release["graph"], release["bank"], stage, root, readers)
        info = json.loads((root/"graph-io.json").read_bytes())
        parts = info.pop("parts")
        info.update(stage=stage, gets=len(parts), bytes=sum(x["size"] for x in parts))
        for field in ("get", "hash", "write"):
            info[field+"_sum_s"] = round(sum(x[field] for x in parts), 6)
        before = resource.getrusage(resource.RUSAGE_SELF)
        with path.open("rb") as fd:
            start = time.monotonic()
            with mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
                info["map_s"] = time.monotonic()-start
                start = time.monotonic()
                info["probe"] = sum(mapped[x["index"]*s3_graph.LIMIT] for x in parts)
                info["first_page_s"] = time.monotonic()-start
        after = resource.getrusage(resource.RUSAGE_SELF)
        info.update(map_major=after.ru_majflt-before.ru_majflt, map_minor=after.ru_minflt-before.ru_minflt)
        return info


if __name__ == "__main__":
    client = s3_graph.client("us-east-2")
    version = json.loads(Path("release.json").read_text())
    with Path("readers.jsonl").open("x") as out:
        for width in (1, 2, 4):
            for part in (1, 2):
                result = trial(client, os.environ["BUCKET"], version, part, width, ".")
                print(json.dumps(result), file=out, flush=True)
