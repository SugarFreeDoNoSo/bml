import unittest

from qwen4.suite_report import summarize_suite


class Suite(unittest.TestCase):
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

    def test_reject_inconsistent_trace(self):
        for before, after in [("COMPLETE", ""), ("560,", "559,"), ("prompt_id=2", "prompt_id=1"),
                              ("threads=1", "threads=2"), ("eog=1", "eog=0"),
                              ("full=1", "full=2"), ("avoided=0", "avoided=1"),
                              ("rounds=2", "rounds=1"), ("8,9,", "8,100,"),
                              ("p50_s=1", "p50_s=nan"), ("decode_n=3", "decode_n=2")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                summarize_suite(self.log.replace(before, after, 1))
