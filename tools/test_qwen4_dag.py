from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen4 import s3_graph as store
from test_qwen4_s3 import Bucket


def example(bank, size):
    rows = ["E 0 0 0 0"]
    for layer in range(40):
        for mix, op, join in (("M", "L" if layer % 4 != 3 else "Q", "R"), ("F", "X", "T")):
            i = len(rows)
            rows.extend([f"{mix} {layer} {i} 0 0", f"{op} {layer} {i+1} 0 0",
                         f"{join} {layer} {i} {i+2} {i+1}"])
    rows.append(f"H 39 {len(rows)} 0 0")
    return "\n".join([f"BMLXDAG1 {bank} {size} 20 {len(rows)} 3", *rows, "3", "1", "2"])


class DistributedGraph(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s3 = Bucket()
        self.bank = store.sha(b"verified")
        self.s3.objects[f"q4/{self.bank}/manifest.json"] = b"verified"
        self.payload = bytes(range(1, 80))
        self.digest = store.sha(self.payload)
        self.plan = example(self.bank, len(self.payload))
        (self.root/"graph.dag").write_text(self.plan)
        (self.root/"plan.json").write_text(json.dumps(dict(manifest=self.bank)))
        (self.root/"core.bmlx").write_bytes(self.payload)
        (self.root/"core.sha256").write_text(self.digest)
        small = patch.object(store, "LIMIT", 32)
        small.start()
        self.addCleanup(small.stop)
        with redirect_stdout(io.StringIO()):
            self.release = store.publish(self.s3, "test", self.root, self.root/"graph.dag")
        self.prefix = f"q4/graph/{self.digest}/"

    def get(self, stage):
        directory = self.root/str(stage)
        directory.mkdir()
        with redirect_stdout(io.StringIO()):
            return store.restore(self.s3, "test", self.release, self.bank, stage, directory)

    def test_concurrent_reader_counts_and_sparse_cache(self):
        from concurrent.futures import ThreadPoolExecutor
        from qwen4.graph_io import evict
        cache = self.root/"cache"

        def get(j):
            stage = (j%3)+1
            dest = self.root/f"concurrent-{j}"
            dest.mkdir()
            path = store.restore(self.s3, "test", self.release, self.bank, stage, dest,
                                 readers=(1,2,4)[j%3], cache=cache)
            return path.read_bytes()
        with ThreadPoolExecutor(3) as pool:
            a,b,whole = list(pool.map(get, range(3)))
        self.assertEqual(whole, self.payload)
        self.assertEqual(a, self.payload[:64]+bytes(15))
        self.assertEqual(b, self.payload[:32]+bytes(32)+self.payload[64:])
        self.assertEqual(len([k for k in self.s3.reads if k.startswith(self.prefix)]), 3)
        digest = store.sha(self.payload[:32])
        evict(cache,digest)
        self.assertFalse((cache/digest).exists())
        (cache/digest).write_bytes(bytes(32))
        self.assertEqual(get(5), self.payload)
        self.assertEqual((cache/digest).read_bytes(), self.payload[:32])

    def test_bad_parallel_candidate_never_publishes(self):
        original = self.s3.get_object
        key = self.prefix+"1.bmlx"
        def damaged(**kwargs):
            reply = original(**kwargs)
            if kwargs["Key"] == key:
                if mode == "wrong":
                    reply["ContentRange"] = "bytes 0-31/64"
                elif mode == "short":
                    reply["Body"] = io.BytesIO(b"x")
                else:
                    reply["Body"] = io.BytesIO(bytes(32))
            return reply
        self.s3.get_object = damaged
        cache = self.root/"cache"
        for mode in ("short","wrong","hash"):
            dest = self.root/mode
            dest.mkdir()
            with self.assertRaises(ValueError):
                store.restore(self.s3, "test", self.release, self.bank, 3, dest, 4, cache)
            self.assertFalse((dest/"graph.dag").exists())
            self.assertFalse((dest/"weights.map").exists())
            self.assertFalse((cache/store.sha(self.payload[32:64])).exists())

    def test_sparse_ownership_and_joint_coverage(self):
        a = self.get(1).read_bytes()
        self.assertNotIn(self.prefix+"2.bmlx", self.s3.reads)
        self.s3.reads.clear()
        b = self.get(2).read_bytes()
        self.assertNotIn(self.prefix+"1.bmlx", self.s3.reads)
        self.assertEqual(a, self.payload[:64]+bytes(15))
        self.assertEqual(b, self.payload[:32]+bytes(32)+self.payload[64:])
        self.assertEqual(self.get(3).read_bytes(), self.payload)
        self.assertEqual(bytes(x | y for x, y in zip(a, b)), self.payload)

    def test_invalid_dag(self):
        for old, new in (("R 0 1 3 2", "R 0 1 3 4"), ("Q 3", "X 3"), ("H 39", "H 40"),
                         ("3\n1\n2", "3\n1\n0"), ("20 242", "40 242")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                store.layout(self.plan.replace(old, new), self.bank, len(self.payload))

    def test_partial_or_wrong_bytes(self):
        self.s3.objects[self.prefix+"1.bmlx"] = bytes(32)
        with self.assertRaisesRegex(ValueError, "part digest"):
            self.get(1)
        self.assertFalse((self.root/"1/graph.dag").exists())
        self.s3.objects[self.prefix+"2.bmlx"] = bytes(5)
        with self.assertRaisesRegex(ValueError, "part length"):
            self.get(2)
        self.s3.objects[f"q4/graph/{self.release}.json"] += b" "
        with self.assertRaisesRegex(ValueError, "release digest"):
            self.get(3)


class OhioGraph(unittest.TestCase):
    def test_id_only_accounting(self):
        from qwen4.suite_report import summarize_suite

        root = Path(__file__).resolve().parents[1]/"openspec/changes/qwen4-bmlx-16/dag"
        # Reuse historical lane lengths with synthetic protocol-v2 counters.
        trace = (root/"parked.txt").read_text().replace("DAG stage=1", "DAG stage=1 protocol=2")
        with self.assertRaisesRegex(ValueError, "peer token accounting"):
            summarize_suite(trace)
        # 2 lanes x (8 + 3*64 decode steps + 4 first tokens), including warm-up.
        trace = trace.replace("logits=619806720", "logits=0 ids=408 id_bytes=1632 ack_stats_bytes=14880")
        self.assertEqual(len(summarize_suite(trace)), 4)
        for old, new in (("logits=0", "logits=4"), ("ids=408", "ids=390"),
                         ("id_bytes=1632", "id_bytes=1636"), ("ack_stats_bytes=14880", "")):
            with self.subTest(old=old), self.assertRaisesRegex(ValueError, "peer token accounting"):
                summarize_suite(trace.replace(old, new))
        single = (root/"single.txt").read_text().replace("DAG stage=3", "DAG stage=3 protocol=2")
        single = single.replace("PEER rounds=0", "PEER rounds=0 ids=0 id_bytes=0 ack_stats_bytes=0")
        self.assertEqual(len(summarize_suite(single)), 4)

    def test_emitted_program_and_trace_parity(self):
        from qwen4.compare_full import compare
        from qwen4.validate import single

        root = Path(__file__).resolve().parents[1]/"openspec/changes/qwen4-bmlx-16/dag"
        control = (root/"control.txt").read_text()
        bank = single(control, "S3")["manifest"]
        plan = (root/"graph.dag").read_text()
        masks = store.layout(plan, bank, 14777028608)
        self.assertEqual([masks.count(i) for i in (1, 2, 3)], [43, 1, 12])
        for mode in ("active", "single", "parked"):
            with self.subTest(mode=mode):
                trace = (root/(mode+".txt")).read_text()
                summary = compare(control, trace)
                self.assertEqual(summary["graph"]["decode_tokens"], 384)
                self.assertEqual(summary["graph"]["output_ids"], 390)
                self.assertEqual(single(trace, "DAG")["ops"], "243")
                counters = single(trace, "PEER")
                self.assertEqual(int(counters["rounds"]), 0 if mode == "single" else 232)
                if mode != "single":
                    # 4 prefills x 56 tokens, 16 warm-up tokens, 384 measured.
                    self.assertEqual(int(counters["residual"]), 624*2048*4*4)
                    self.assertEqual(int(counters["logits"]), 624*248320*4)
