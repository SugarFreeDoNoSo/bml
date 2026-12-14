import json
import unittest
from pathlib import Path

from qwen4.validate import summarize


class QwenTrace(unittest.TestCase):
    def test_recorded_worker_counts_replay_the_same_continuation(self):
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16"
        results = []
        for folder, workers, steps in [("traces64", 16, 64), ("traces4", 4, 192)]:
            path = root / folder
            data = summarize((path / "reference.txt").read_text(),
                             (path / "distributed.txt").read_text())
            self.assertEqual(data, json.loads((path / "summary.json").read_text()))
            self.assertEqual(int(data["resident"]["nodes"]), workers)
            self.assertEqual(data["measured_decode_tokens"], steps)
            self.assertEqual(data["max_abs"], 0)
            results.append(data)
        for key in ["prompt_ids", "generated_ids", "logits_per_position"]:
            self.assertEqual(results[0][key], results[1][key])

    def setUp(self):
        header = "PROMPT n=2 vocab=20 ids=1,2,\n"
        ids = ",".join(map(str, range(9)))
        self.local = header + f"RUN rep=-1 ids={ids}\nCOMPLETE\n"
        self.remote = header + "".join(f"JOIN {i}\n" for i in range(16))
        self.remote += "RESIDENT nodes=16\n"
        self.remote += "".join(f"CHECK {i} got={i} ref={i} max_abs=0 bad=0\n"
                               for i in range(9))
        for rep, t in enumerate([35, 1, 2, 3]):
            self.remote += (f"RUN rep={rep} prefill_s=4 decode_n=8 decode_s={t} "
                            f"tps={8/t} wait_s=0.25 ids={ids} calls=" + "200,"*16 + "\n")
        self.remote += "COMPLETE\n"

    def test_uses_sum_of_decode_times_and_excludes_warmup(self):
        result = summarize(self.local, self.remote)
        self.assertEqual(result["tokens_per_s"], 4)
        self.assertEqual(result["moe_fraction"], .125)

    def test_rejects_missing_work_and_inconsistent_traces(self):
        for old, new in [
            ("COMPLETE", ""), ("JOIN 11", "JOIN 10"), ("nodes=16", "nodes=8"),
            ("200,200,", "400,0,"), ("200,", "199,"), ("got=2", "got=3"),
            ("bad=0", "bad=1"), ("max_abs=0", "max_abs=nan"),
            ("rep=3", "rep=4"), ("decode_n=8", "decode_n=9"),
            ("tps=8.0", "tps=100"), ("decode_s=1 ", "decode_s=0 "),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                summarize(self.local, self.remote.replace(old, new, 1))

    def test_continuation_checks_prefix_and_accounting(self):
        prefix = self.remote.split("RUN rep=1")[0]
        row = ("RUN rep=1 prefill_s=3 decode_n=64 decode_s=16 tps=4 wait_s=2 "
               "ids=0,1,2,3,4,5,6,7,8," + "1,"*56 + " calls=" + "1320,"*16 + "\nCOMPLETE\n")
        result = summarize(self.local, prefix + row)
        self.assertEqual(result["measured_decode_tokens"], 64)
        self.assertEqual(len(result["generated_ids"]), 65)
        with self.assertRaises(ValueError):
            summarize(self.local, prefix + row.replace("7,8,", "7,9,"))
        with self.assertRaises(ValueError):
            summarize(self.local, prefix + row.replace("1320,", "200,"))

    def test_four_threads_and_balanced_residency(self):
        inventory = "".join(f"WORKER id={i} threads=1 experts=2560 rss_kib=4567000\n"
                            for i in range(4))
        old = "".join(f"JOIN {i}\n" for i in range(4, 16))
        data = self.remote.replace(old, inventory).replace("nodes=16", "nodes=4")
        data = data.replace("200,"*16, "800,"*4)
        self.assertEqual(summarize(self.local, data)["tokens_per_s"], 4)
        for before, after in [("threads=1", "threads=2"), ("experts=2560", "experts=640"),
                              ("id=2 ", "id=1 "), (inventory, ""), ("800,", "799,")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                summarize(self.local, data.replace(before, after, 1))
