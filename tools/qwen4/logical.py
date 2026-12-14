"""Compare sealed bank contents independently of physical expert placement."""
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from .s3_artifacts import BUNDLE, HEADER, MAGIC, VERSION, CHUNK, require, validate
else:
    from s3_artifacts import BUNDLE, HEADER, MAGIC, VERSION, CHUNK, require, validate


def identity(folder):
    plan = json.loads((folder/"plan.json").read_bytes())
    bank = plan["manifest"]
    nodes = plan["workers"]
    root = folder/"experts"
    manifest = validate((root/"manifest.json").read_bytes(),bank,nodes)
    tensors = {}
    for owner, objects in enumerate(manifest["shards"]):
        for item in objects:
            with (root/item["file"]).open("rb") as src:
                header = src.read(HEADER.size)
                digest = hashlib.sha256(header)
                *prefix, count, size = HEADER.unpack(header)
                require(prefix == [MAGIC,VERSION,BUNDLE,owner,0,0] and
                        size+len(header)==item["bytes"], "envelope")
                for _ in range(count):
                    head = src.read(HEADER.size)
                    magic, version, kind, key, typ, row, n, length = HEADER.unpack(head)
                    require((magic, version)==(MAGIC,VERSION) and kind <= 2 and key < 10240 and
                            key%nodes == owner and (key,kind) not in tensors and not row and
                            n == (2048 if kind==2 else 512) and 0 < length < 1 << 20, "matrix")
                    value = src.read(length)
                    require(len(value)==length, "short matrix")
                    digest.update(head)
                    digest.update(value)
                    tensors[key,kind] = hashlib.sha256(head+value).digest()
                require(src.tell()==item["bytes"] and not src.read(1) and
                        digest.hexdigest()==item["sha256"], "bank digest")
    require(len(tensors)==30720,"missing tensor")
    with (folder/"core.bmlx").open("rb") as f:
        header = f.read(96)
        require(header[:8]==b"BMLXQ4G1" and header[32:]==bank.encode(), "core binding")
        logical, physical = hashlib.sha256(header[:32]), hashlib.sha256(header)
        for block in iter(lambda:f.read(CHUNK), b""):
            logical.update(block)
            physical.update(block)
        require(physical.hexdigest()==(folder/"core.sha256").read_text().split()[0], "core digest")
    graph = (folder/"graph.dag").read_bytes()
    require(graph.startswith(b"BMLXDAG1 "+bank.encode()+b" "), "graph binding")
    return dict(workers=nodes, manifest=bank, matrices=len(tensors),
                matrix_root=hashlib.sha256(b"".join(tensors[k] for k in sorted(tensors))).hexdigest(),
                core=physical.hexdigest(), core_root=logical.hexdigest(),
                dag=hashlib.sha256(graph).hexdigest(),
                dag_root=hashlib.sha256(graph.replace(bank.encode(), b"", 1)).hexdigest())


if __name__=="__main__":
    results = [identity(Path(p)) for p in sys.argv[1:]]
    require(results and len({(r["matrix_root"],r["core_root"],r["dag_root"])
                             for r in results})==1, "unmatched logical workloads")
    print(json.dumps(results,indent=2))
