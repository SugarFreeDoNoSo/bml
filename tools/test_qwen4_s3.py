import hashlib
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest

from qwen4 import s3_artifacts as store


class Bucket:
    def __init__(self):
        self.objects = {}
        self.reads = []

    def put_object(self, Bucket, Key, Body, ChecksumSHA256):
        data = Body if isinstance(Body, bytes) else Body.read()
        if store.base64.b64encode(hashlib.sha256(data).digest()).decode() != ChecksumSHA256:
            raise ValueError("checksum")
        self.objects[Key] = data

    def get_object(self, Bucket, Key):
        self.reads.append(Key)
        return {"ContentLength": len(self.objects[Key]), "Body": io.BytesIO(self.objects[Key])}


class Artifacts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for node in range(4):
            for index in (0, 1):
                header = store.HEADER.pack(store.MAGIC, 2, store.BUNDLE, node, 0, 0, 1, 96)
                (self.root / f"w{node}-{index}.bmlx").write_bytes(header + bytes([node+index])*96)
        self.digest = store.seal(self.root, 4)
        self.prefix = "q4/" + self.digest + "/"
        self.bucket = Bucket()
        store.publish(self.bucket, "test", self.root, 4)

    def transfer(self, fail=False):
        a, b = socket.socketpair()
        with a, b:
            b.sendall(store.HEADER.pack(store.MAGIC, 2, store.READY, 2, 1, 0, 4, 0)
                      + self.digest.encode())
            if fail:
                with self.assertRaises(ValueError):
                    store.download(self.bucket, "test", a)
            else:
                store.download(self.bucket, "test", a)
            a.shutdown(socket.SHUT_WR)
            return b.makefile("rb").read()

    def test_only_assigned_shard_and_receipt(self):
        out = self.transfer()
        expected = [self.prefix + k for k in ("manifest.json", "w2-0.bmlx", "w2-1.bmlx")]
        self.assertEqual(self.bucket.reads, expected)
        self.assertEqual(out[:-40], b"".join(self.bucket.objects[k] for k in expected[1:]))
        self.assertEqual(store.HEADER.unpack(out[-40:-8]),
                         (store.MAGIC, 2, store.READY, 2, 0, 0, 2, 8))

    def test_corrupt_content_has_no_ready_receipt(self):
        key = self.prefix + "w2-1.bmlx"
        data = self.bucket.objects[key]
        self.bucket.objects[key] = data[:-1] + b"x"
        self.assertEqual(len(self.transfer(True)), 256)
        self.bucket.objects[key] = data[:-1]
        self.assertEqual(len(self.transfer(True)), 128)
        self.bucket.objects[self.prefix+"manifest.json"] += b" "
        self.assertEqual(self.transfer(True), b"")

    def test_bad_topology_paths_and_publication_order(self):
        body = (self.root / "manifest.json").read_bytes()
        with self.assertRaises(ValueError):
            store.validate(body, self.digest, 16)
        for key, value in (("file", "../w1-2.bmlx"), ("bytes", store.LIMIT+1), ("sha256", "x")):
            doc = json.loads(body)
            doc["shards"][2][1][key] = value
            data = json.dumps(doc).encode()
            with self.assertRaises(ValueError):
                store.validate(data, store.sha(data), 4)
        (self.root / "w0-1.bmlx").write_bytes(b"changed")
        bucket = Bucket()
        with self.assertRaises(ValueError):
            store.publish(bucket, "test", self.root, 4)
        self.assertNotIn(self.prefix+"manifest.json", bucket.objects)

    def test_recorded_s3_restarts_against_tcp(self):
        from qwen4.suite_report import summarize_suite
        from qwen4.validate import numbers, records, single
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16/s3"
        tcp = (root / "tcp.txt").read_text()
        report = summarize_suite(tcp)
        self.assertEqual(report, json.loads((root / "tcp.json").read_text()))
        reference = [numbers(l["ids"]) for l in records(tcp, "LANE")]
        pinned = json.loads((root / "ohio.json").read_text())["inventory"]["manifest"][0].split("/")[1]
        for case in (1, 2, 3):
            log = (root / f"s3-{case}.txt").read_text()
            self.assertEqual(summarize_suite(log), json.loads((root / f"s3-{case}.json").read_text()))
            s3 = single(log, "S3")
            self.assertEqual(s3, dict(objects="68", bytes="18120378496", manifest=pinned,
                                      coordinator_weight_bytes="0"))
            for worker in records(log, "FETCH"):
                self.assertEqual((worker["objects"], worker["bytes"], worker["records"]),
                                 ("17", "4530094624", "7680"))
            self.assertEqual([numbers(l["ids"]) for l in records(log, "LANE")],
                             reference if case == 1 else reference[:2])
            for a, b in (("FETCH id=1", "FETCH id=0"), ("objects=17", "objects=18"),
                         ("coordinator_weight_bytes=0", "coordinator_weight_bytes=1"),
                         ("bytes=4530094624", "bytes=1"), ("mode=s3", "mode=tcp"),
                         ("get_s=", "get_s=-"), ("S3 manifest=", "S3 manifest=ZZ")):
                with self.subTest(case=case, a=a), self.assertRaises(ValueError):
                    summarize_suite(log.replace(a, b, 1))
