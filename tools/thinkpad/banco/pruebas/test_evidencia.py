"""Check the shipped measurements without a model, compiler or Windows runtime."""
import json
from pathlib import Path
import statistics
import unittest

HERE = Path(__file__).resolve().parent
MANIFEST = "f4c3738b18e7045c3719d5cc84e50c6284d66d2217a110a6b55a753e1d15e565"
VARIANTS = {"A": "banco", "B": "bmlx", "C": "llama.cpp"}


def read(name):
    return (HERE / name).read_text(encoding="utf-8-sig")


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in read("serie.jsonl").splitlines()]
        cls.medians = json.loads(read("medianas.json"))

    def test_order_and_resets(self):
        self.assertEqual(len(self.rows), 39)
        self.assertEqual([d["variant"] for d in self.rows[:3]], list(VARIANTS.values()))
        for rep, order in enumerate(["ABC", "BCA", "CAB", "ACB", "CBA", "BAC"], 1):
            group = [r for r in self.rows if r["rep"] == rep]
            self.assertEqual([r["variant"] for r in group], [VARIANTS[k] for k in order for _ in range(2)])
            self.assertEqual([r["newProcess"] for r in group], [True, False] * 3)
            for i in (0, 2, 4):
                self.assertEqual(group[i]["pid"], group[i+1]["pid"])
                self.assertEqual(group[i]["executable"], group[i+1]["executable"])
                self.assertEqual(group[i].get("bank"), group[i+1].get("bank"))

    def test_identical_workload(self):
        initial = self.rows[0]
        self.assertEqual(len(initial["inputIds"]), 65)
        self.assertEqual(len(initial["ids"]), 48)
        for d in self.rows:
            self.assertEqual((d["input"], d["generated"], d["reused"]), (65, 48, 0))
            self.assertEqual(d["inputIds"], initial["inputIds"])
            self.assertEqual(d["prompt"], initial["prompt"])
            self.assertEqual(d["teacherForced"], d["rep"] != 0)
            self.assertEqual(d["limit"], 7680 * 2**20)
            self.assertTrue(d["mmap"] and d["first"] > 0 and d["elapsed"] > d["first"])
            self.assertLess(abs((d["generated"]-1) * 1000 / d["rate"] - (d["elapsed"]-d["first"])), 2)
            self.assertEqual(len(d["predicted"]), 48)
            if d["teacherForced"] or d["variant"] != "llama.cpp":
                self.assertEqual(d["ids"], initial["ids"])
                self.assertEqual(d["answer"], initial["answer"])
            if d["variant"] != "llama.cpp":
                self.assertEqual(d["predicted"], initial["ids"])
                self.assertEqual((d["experts"], d["pairs"]), (35344, 4707))
            else:
                self.assertEqual((d["experts"], d["pairs"]), (0, 0))
            self.assertEqual(d["avxRows"], d["experts"] * 3072)
            self.assertEqual("bank" in d, d["variant"] == "banco")
            if "bank" in d:
                bank = d["bank"]
                self.assertEqual(bank["manifest"], MANIFEST)
                self.assertEqual((bank["seen"], bank["experts"], bank["files"]), (4407, 10240, 80))
                self.assertEqual(bank["tileVisits"], (d["experts"] - d["pairs"]) * 56)
                self.assertEqual(bank["recordVisits"], (d["experts"] - d["pairs"]) * 93)

    def test_displayed_results(self):
        self.assertEqual(len(self.medians), 6)
        self.assertEqual({(r["variant"],r["newProcess"]) for r in self.medians},
                         {(v, new) for v in VARIANTS.values() for new in [True, False]})
        for d in self.medians:
            rows = [r for r in self.rows if r["rep"] and r["variant"] == d["variant"]
                    and r["newProcess"] == d["newProcess"]]
            self.assertEqual(len(rows), 6)
            self.assertEqual(d["n"], len(rows))
            for key in ("rate", "first", "elapsed", "wallMs", "pageFaults", "peakWorkingSet", "available"):
                self.assertEqual(d[key], round(statistics.median(r[key] for r in rows), 4))
            for op, key in [(min, "rateMin"), (max, "rateMax")]:
                self.assertEqual(d[key], round(op(r["rate"] for r in rows), 4))

    def test_persisted_bank(self):
        report = json.loads(read("persistencia.json"))
        self.assertEqual(report["filesUnchanged"], 84)
        a, b = report["observations"]
        self.assertIn("GGUF_GUARD", b["guard"])
        self.assertNotEqual(a["first"]["pid"], b["first"]["pid"])
        for turn in ("first", "second"):
            self.assertEqual(a[turn]["answer"], b[turn]["answer"])
            self.assertEqual(a[turn]["avxRows"], b[turn]["avxRows"])
            for run in [a, b]:
                self.assertEqual(run[turn]["bank"]["manifest"], MANIFEST)
                self.assertEqual(run[turn]["reused"] > 0, turn == "second")


if __name__ == "__main__":
    unittest.main()
