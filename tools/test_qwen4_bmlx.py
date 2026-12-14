import unittest

from qwen4.validate import summarize


class QwenTrace(unittest.TestCase):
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
