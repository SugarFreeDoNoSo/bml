"""Build reproducible artifacts, verify responses and test the zipped bootstrap on loopback."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import tempfile
import threading
import time
import zipfile

GROUPS = 1444
BLOCK = 12 + 17 * GROUPS
KEY = "probe/v1/fixture.bmlx"
MAG = [0, .5, 1, 1.5, 2, 3, 4, 6]


def fixture():
    data = bytearray()
    expected = []
    for b in range(8):
        data.extend(struct.pack("<4sII", b"BMLX", 1, GROUPS))
        value = 0.
        for j in range(GROUPS):
            low = (b+j) % 8
            high = (2*b+j//3) % 8
            power = (b+j) % 3 - 1
            data.extend(bytes([low+16*(8+high)])*16 + bytes([127+power]))
            value += 16 * (MAG[low]+MAG[high]) * 2.**power
        expected.append(value)
    return bytes(data), expected


def package(binary, out):
    out.mkdir(parents=True, exist_ok=True)
    import re
    symbols = subprocess.check_output(["objdump","-T",binary],text=True)
    versions = [tuple(map(int, v.split("."))) for v in re.findall(r"GLIBC_([0-9.]+)", symbols)]
    if not versions or max(versions) > (2,34):
        raise ValueError("bootstrap exceeds the AL2023 glibc ABI")
    elf = subprocess.check_output(["readelf","-h",binary],text=True)
    if "X86-64" not in elf:
        raise ValueError("bootstrap architecture disagrees with template")
    info = zipfile.ZipInfo("bootstrap")
    info.create_system = 3
    info.external_attr = 0o100755 << 16
    with zipfile.ZipFile(out/"bootstrap.zip", "w") as z:
        z.writestr(info, binary.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    data, expected = fixture()
    (out/"fixture.bmlx").write_bytes(data)
    manifest = {"expected": expected, "block_bytes": BLOCK, "object_bytes":len(data),
                "fixture_sha256":hashlib.sha256(data).hexdigest(),
                "zip_sha256":hashlib.sha256((out/"bootstrap.zip").read_bytes()).hexdigest()}
    if (out/"bootstrap.zip").stat().st_size > 16*1024**2:
        raise ValueError("ZIP exceeds admission limit")
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def verify(reply, event, expected):
    first, count = event["first"], event["count"]
    if (reply["first"] != first or reply["count"] != count or reply["bytes"] != count*BLOCK
            or reply["partials"] != expected[first:first+count]
            or reply["first_in_process"] != (reply["sequence"] == 0)):
        raise ValueError("response disagrees with fixture manifest")


def smoke(out):
    events = queue.Queue()
    replies = queue.Queue()
    requests = []
    state = {"bad_range": False}
    data, expected = fixture()
    if (out/"fixture.bmlx").read_bytes() != data:
        raise ValueError("fixture mismatch")

    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_bytes(self, status, body, headers=None):
            self.send_response(status)
            for key,value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.endswith("/runtime/invocation/next"):
                event, request = events.get()
                self.send_bytes(200,json.dumps(event).encode(),{
                    "Lambda-Runtime-Aws-Request-Id":request,
                    "Lambda-Runtime-Deadline-Ms":str(int(time.time()*1000)+5000),
                    "Lambda-Runtime-Invoked-Function-Arn":"arn:aws:lambda:us-east-2:000000000000:function:offline"})
            elif self.path.split("?")[0] == "/fixture-bucket/"+KEY:
                value = self.headers["Range"]
                requests.append(value)
                if state.get("unavailable"):
                    self.send_bytes(503,b"")
                    return
                lo, hi = map(int,value.removeprefix("bytes=").split("-"))
                self.send_bytes(206,data[lo:hi+1],{"Content-Range":
                    f"bytes {lo}-{hi}/{len(data) + int(state['bad_range'])}"})
            else:
                self.send_bytes(404,b"")

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            replies.put((self.path.split("/")[-1], json.loads(body)))
            self.send_bytes(202,b"")

    server = ThreadingHTTPServer(("127.0.0.1",0),Endpoint)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    port = str(server.server_port)
    env = {"AWS_LAMBDA_RUNTIME_API":"127.0.0.1:"+port, "AWS_LAMBDA_FUNCTION_NAME":"offline",
           "AWS_LAMBDA_FUNCTION_VERSION":"$LATEST","AWS_LAMBDA_FUNCTION_MEMORY_SIZE":"256",
           "PROBE_BUCKET":"fixture-bucket","MOCK_S3_PORT":port,"AWS_REGION":"us-east-2",
           "AWS_EC2_METADATA_DISABLED":"true"}
    try:
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(out/"bootstrap.zip") as z:
            binary=Path(tmp)/"bootstrap"
            binary.write_bytes(z.read("bootstrap"))
            binary.chmod(0o755)
            process=subprocess.Popen([binary,"--offline"],env=env)
            try:
                cases=[({"first":i,"count":1},"response") for i in range(8)]
                cases.extend([({"first":0,"count":8},"response"),({"first":0,"count":8},"response"),({"first":7,"count":2},"error"),
                              ({"first":0,"count":1},"error"),({"first":0,"count":1},"error")])
                for i,(event,status) in enumerate(cases):
                    state["bad_range"]=i==11
                    state["unavailable"]=i==12
                    events.put((event,f"request-{i}"))
                    kind,reply=replies.get(timeout=12)
                    if kind!=status:
                        raise RuntimeError((kind,reply))
                    if kind=="response":
                        verify(reply,event,expected)
                        assert reply["sequence"]==i and reply["instance"]=="request-0"
                ranges=[f"bytes={i*BLOCK}-{(i+1)*BLOCK-1}" for i in range(8)]
                assert requests==ranges+[f"bytes=0-{8*BLOCK-1}"]*2+[ranges[0]]*2
            finally:
                process.terminate()
                process.wait(timeout=5)
    finally:
        server.shutdown()
        server.server_close()
    print("Loopback bootstrap: 10 verified responses, 3 rejected cases, 12 exact GETs including a single 503 attempt.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--binary",type=Path)
    args=p.parse_args()
    if args.binary:
        print(json.dumps(package(args.binary,args.output)))
    smoke(args.output)
