import json
import unittest
from pathlib import Path

from qwen4.validate import numbers, records

from qwen4.suite_report import summarize_suite


class Suite(unittest.TestCase):
    def test_ohio_cohorts(self):
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16"
        trace = (root / "concurrency/suite.txt").read_text()
        summary = summarize_suite(trace)
        self.assertEqual(summary, json.loads((root / "concurrency/summary.json").read_text()))
        self.assertEqual([x["steps_per_lane"] for x in summary[-3:]],
                         [[256], [256]*2, [128]*4])
        ids = {(int(l["id"]), int(l["prompt_id"])): numbers(l["ids"])
               for l in records(trace, "LANE")}
        prime_ids = json.loads((root / "traces4/summary.json").read_text())["generated_ids"]
        for case in (1, 2, 3):
            self.assertEqual(ids[case, 0], prime_ids)
        for prompt in (1, 2):
            self.assertEqual(ids[9, prompt][:129], ids[10, prompt])
        # This is a trace of an observed numerical divergence, not a parity claim.
        self.assertEqual(summary[9]["comparisons"][0]["common_prefix"], 7)

    def test_recorded_grouped_transport_and_long_runs(self):
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16/long"
        trace = (root / "suite.txt").read_text()
        report = summarize_suite(trace)
        self.assertEqual(report, json.loads((root / "summary.json").read_text()))
        self.assertEqual([r["steps_per_lane"] for r in report],
                         [[n, n] for n in (8, 64, 64, 1024, 2048)])
        self.assertEqual([r["grouped"] for r in report], [1, 0, 1, 1, 1])
        self.assertLess(report[2]["requests"], report[1]["requests"])
        self.assertEqual(report[2]["evaluations"], report[1]["evaluations"])
        ids = {(int(l["id"]), int(l["prompt_id"])): numbers(l["ids"])
               for l in records(trace, "LANE")}
        for prompt in (1, 2):
            self.assertEqual(ids[1, prompt], ids[2, prompt])
        self.assertEqual([len(r["windows"]) for r in report[-2:]], [4, 8])

    def setUp(self):
        self.log = "PROMPT vocab=100\n"
        for i in range(4):
            self.log += f"WORKER id={i} threads=1 experts=2560\n"
        self.log += """RESIDENT nodes=4
BEGIN id=0 first=1 lanes=1 steps=2 chunk=1 reuse=0 threads=2
MEASURE id=0 prompt=2 prefill_s=1 decode_n=2 rounds=2 full=2 decode_s=2 p50_s=1 p95_s=1 moe_s=0.2 cpu_s=2 major=0 rss_kib=100 avoided=0 calls=320,320,320,320,
LANE id=0 prompt_id=1 input=2 eog=0 ids=5,6,7,
BEGIN id=1 first=1 lanes=2 steps=2 chunk=2 reuse=1 threads=2
MEASURE id=1 prompt=4 prefill_s=1 decode_n=3 rounds=2 full=1 decode_s=2 p50_s=0.9 p95_s=1.1 moe_s=0.5 cpu_s=3 major=0 rss_kib=100 avoided=90 calls=560,560,560,560,
LANE id=1 prompt_id=1 input=2 eog=0 ids=5,6,7,
LANE id=1 prompt_id=2 input=2 eog=1 ids=8,9,
COMPLETE
"""

    def test_early_end_and_throughput(self):
        one, two = summarize_suite(self.log)
        self.assertEqual(one["aggregate_tps"], 1)
        self.assertEqual(two["aggregate_tps"], 1.5)
        self.assertEqual(two["per_lane_tps"], [1, .5])
        self.assertEqual(two["avoided_bytes"], 90*8192)
        self.assertEqual(two["comparisons"][0]["common_prefix"], 3)
        variant = self.log.replace("5,6,7,", "5,6,8,", 1)
        self.assertEqual(summarize_suite(variant)[1]["comparisons"][0]["common_prefix"], 2)

    def test_grouped_transfers_and_windows(self):
        base = self.log.split("BEGIN")[0]
        ids = "4,"*257
        trace = base + f"""BEGIN id=0 first=1 lanes=2 steps=256 chunk=8 reuse=1 threads=2 grouped=1 fixed=1
WINDOW id=0 step=256 tokens=512 seconds=128
MEASURE id=0 prompt=4 prefill_s=2 decode_n=512 rounds=256 full=256 decode_s=128 p50_s=0.5 p95_s=0.6 moe_s=10 cpu_s=200 major=1 rss_kib=42 avoided=81920 requests=40960 calls=41280,41280,41280,41280,
LANE id=0 prompt_id=1 input=2 masked=1 eog=0 ids={ids}
LANE id=0 prompt_id=2 input=2 masked=0 eog=0 ids={ids}
COMPLETE
"""
        result, = summarize_suite(trace)
        self.assertEqual(result["evaluations"], 512*320)
        self.assertEqual(result["request_bytes"], 40960*32+512*320*8+81920*8192)
        self.assertEqual(result["windows"][0]["tps"], 4)
        for before, after in [("tokens=512", "tokens=256"), ("step=256", "step=255"),
                              ("seconds=128", "seconds=127"), ("grouped=1", "grouped=0"),
                              ("requests=40960", "requests=40959"), ("masked=1", "masked=258"),
                              ("eog=0", "eog=1"), ("fixed=1", "fixed=0"),
                              ("WINDOW", "MISSING")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                summarize_suite(trace.replace(before, after, 1))

    def test_shared_and_tcp_evidence(self):
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16"
        directory = root / "hybrid"
        baseline = (root / "long/suite.txt").read_text()
        reference = [numbers(l["ids"]) for l in records(baseline, "LANE") if l["id"] == "2"]
        self.assertEqual([len(ids) for ids in reference], [65, 65])
        for name, cap, frames in (("control", 24576, 768000), ("tcp", 1048576, 30720),
                                  ("bulk", 1048576, 30720), ("shared", 0, 0)):
            log = (directory / (name + ".txt")).read_text()
            report = summarize_suite(log)
            self.assertEqual(report, json.loads((directory / (name + ".json")).read_text()))
            transfer, = records(log, "TRANSFER")
            self.assertEqual([int(transfer[k]) for k in ("cap", "frames", "payload")],
                             [cap, frames, 18119393280])
            self.assertEqual([r["steps"] for r in report[:4]], [8, 64, 64, 64])
            for case in (1, 2, 3):
                row = report[case]
                self.assertEqual(row["steps_per_lane"], [64, 64])
                self.assertEqual(row["evaluations"], 40960)
                self.assertEqual(row["requests"], 0 if name == "shared" else 10067)
                actual = [numbers(l["ids"]) for l in records(log, "LANE")
                          if int(l["id"]) == case]
                if name == "shared":
                    # Across hosts, the first greedy continuation diverged at ID 8.
                    self.assertEqual(actual[0][:7], reference[0][:7])
                    self.assertEqual((actual[0][7], reference[0][7]), (885, 34704))
                    self.assertEqual(actual[1], reference[1])
                    if case == 1:
                        first_run = actual
                    self.assertEqual(actual, first_run)
                else:
                    self.assertEqual(actual, reference)
            if name == "bulk":
                bundle, = records(log, "BUNDLES")
                self.assertEqual(bundle, dict(cap="268435456", count="68", largest="268384512"))
                for a, b in (("count=68", "count=67"), ("largest=268384512", "largest=268435457"),
                             ("BUNDLES", "MISSING")):
                    with self.subTest(a=a), self.assertRaises(ValueError):
                        summarize_suite(log.replace(a, b))
            if cap:
                for a, b in [("frames=" + str(frames), "frames=3"),
                             ("cap=" + str(cap), "cap=0"), ("payload=18119393280", "payload=1")]:
                    with self.subTest(a=a), self.assertRaises(ValueError):
                        summarize_suite(log.replace(a, b))

    def test_same_host_probe(self):
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16/hybrid"
        results = json.loads((root / "logits.json").read_text())
        self.assertEqual(results["tcp"]["bytes"], 166*248320*4)
        self.assertRegex(results["tcp"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(results["tcp"], results["shared"])
        sequences = []
        for file, mode in (("loopback.txt", "tcp"), ("resident.txt", "shared")):
            log = (root / file).read_text()
            trials = summarize_suite(log)
            self.assertEqual([(t["threads"], t["steps"], t["transport"]) for t in trials],
                             [(2, 8, mode), (4, 8, mode), (2, 64, mode)])
            seq = [numbers(r["ids"]) for r in records(log, "LANE")]
            self.assertEqual(list(map(len, seq)), [9, 9, 9, 9, 65, 65])
            sequences.append(seq)
        self.assertEqual(*sequences)

    def test_shared_bank_accounting(self):
        trace = """PROMPT vocab=100
TRANSFER mode=shared cap=0 frames=0 payload=18119393280
RESIDENT nodes=1 bytes=18119393280 seconds=60
BEGIN id=0 first=1 lanes=1 steps=2 chunk=1 reuse=1 threads=2 grouped=1 fixed=1
MEASURE id=0 prompt=2 prefill_s=1 decode_n=2 rounds=2 full=2 decode_s=2 p50_s=1 p95_s=1 moe_s=0 cpu_s=2 major=0 rss_kib=100 avoided=0 requests=0 calls=640,640,
LANE id=0 prompt_id=1 input=2 masked=0 eog=0 ids=5,6,7,
COMPLETE
"""
        row, = summarize_suite(trace)
        self.assertEqual(row["transport"], "shared")
        self.assertIsNone(row["moe_fraction"])
        self.assertEqual(row["request_bytes"], 0)
        for a, b in [("frames=0", "frames=1"), ("requests=0", "requests=1"),
                     ("threads=2", "threads=4"), ("moe_s=0", "moe_s=1"),
                     ("640,640", "640,639"), ("mode=shared", "mode=tcp"),
                     ("bytes=18119393280", "bytes=42"), ("avoided=0", "avoided=1")]:
            with self.subTest(a=a), self.assertRaises(ValueError):
                summarize_suite(trace.replace(a, b))

    def test_reject_inconsistent_trace(self):
        for before, after in [("COMPLETE", ""), ("560,", "559,"), ("prompt_id=2", "prompt_id=1"),
                              ("threads=1", "threads=2"), ("eog=1", "eog=0"),
                              ("full=1", "full=2"), ("avoided=0", "avoided=1"),
                              ("rounds=2", "rounds=1"), ("8,9,", "8,100,"),
                              ("p50_s=1", "p50_s=nan"), ("decode_n=3", "decode_n=2")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                summarize_suite(self.log.replace(before, after, 1))
