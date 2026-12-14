import json
import unittest

from qwen4.l1_bench import CONTROL, MODES, available, schedule
from qwen4.l1_report import BASE, check_tiles, compare, confirm, incremental_pairs, load_report, parse_panel, read_trial


class L1Checks(unittest.TestCase):
    def test_reproduce_published_results(self):
        evidence = CONTROL.parents[2]/"qwen4-l1-simd/evidence"
        observed = load_report(evidence)
        self.assertEqual(observed, json.loads((evidence/"results.json").read_text()))
        self.assertEqual(observed["trials"], 48)
        self.assertEqual(observed["checked_ids"], 2916)
        self.assertTrue(observed["same_ids_as_historical_control"])

    def test_predeclared_panel(self):
        for modes, size in ((MODES, 48), (MODES[:2], 36)):
            panel = list(schedule(modes))
            self.assertEqual(len(panel), size)
            self.assertEqual(panel.count("l1-0-base-0-2-64"), 3)
            for mode in modes:
                self.assertEqual(panel.count(f"l1-16-{mode}-1-2-64"), 3)
                self.assertEqual(panel.count(f"l1-48-{mode}-1-2-8"), 1)
            self.assertEqual(any("avx512" in x for x in panel), len(modes) == 3)

    def test_isa_requires_two_native_parity_tests(self):
        build = "\n".join(f"L1_TEST dot={m} mixed={k} equal=1 sizes=7"
                          for m in MODES for k in (0, 1))
        self.assertEqual(tuple(available(build)), MODES)
        self.assertEqual(available(build.rsplit("\n", 1)[0]), ["ggml", "avx2"])
        with self.assertRaises(RuntimeError):
            available(build.replace("dot=avx2 mixed=1", "dot=avx2 mixed=0"))

    def test_simd_coverage_and_pairs(self):
        log = ("KERNEL select=portable share_input=1\n"
               "TILES bytes=16384 dot=avx2 pairing=1 evaluations=10 pairs=3 "
               "simd_rows=30720 ggml_rows=0\n")
        self.assertEqual(check_tiles(log, 16, "avx2", 1, 10), 3)
        for key, value in (("pairs=3", "pairs=6"), ("30720", "30719"),
                           ("avx2", "ggml"), ("input=1", "input=0"), ("16384", "8192")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_tiles(log.replace(key, value), 16, "avx2", 1, 10)

    def test_raw_log_and_duplicate_digest(self):
        lines = ["c"*64 + "  "+name for name in ("bmlx-stage", "bmlx-dag", "model/core.bmlx",
                                                  "model/graph.dag", "model/experts/manifest.json")]
        lines.extend(['PARENT "complete"', 'TRIAL {"i":0}', 'L1_TEST dot=ggml'])
        meta, trials = parse_panel(lines)
        self.assertEqual(meta["bank"], "c"*64)
        self.assertEqual(trials, [{"i": 0}])
        with self.assertRaises(ValueError):
            parse_panel(lines+lines[:1])
        with self.assertRaises(ValueError):
            parse_panel(lines[1:])

    def test_historical_child_and_drift(self):
        raw = CONTROL.with_name("timed-4.txt").read_text()
        prefix, body = raw.split("KERNEL ", 1)
        parent = prefix+"PEER "+body.split("PEER ")[1]
        item = dict(i=0, job="l1-0-base-0-2-8", status="REPLICAS group=0 n=1 seconds=30 ok=1",
                    log="KERNEL "+body.split("BEGIN id=1")[0]+"COMPLETE\n")
        ref = read_trial(parent, item, 0, item["job"])
        self.assertAlmostEqual(ref["tps"], 16/2.555853)
        self.assertEqual(compare([ref, ref])[(2, 8)], ref["outputs"])
        altered = dict(item, log=item["log"].replace("ids=637,", "ids=638,"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare([ref, read_trial(parent, altered, 0, item["job"])])
        for bad in [dict(item, i=3), dict(item, status=item["status"].replace("ok=1", "ok=0")),
                    dict(item, log=item["log"].replace("threads=4", "threads=2")),
                    dict(item, log=item["log"].replace("COMPLETE", ""))]:
            with self.assertRaises(ValueError):
                read_trial(parent, bad, 0, item["job"])

    def test_reuse_estimate_subtracts_warm_prefix(self):
        head = dict(lanes=2, steps=8, variant="16-ggml-1", pairs=222, evaluations=23040,
                    outputs=[(34, 0, [1, 2]), (22, 0, [3, 4])])
        tail = dict(head, steps=64, pairs=3806, evaluations=58880,
                    outputs=[(34, 0, [1, 2, 3]), (22, 0, [3, 4, 5])])
        overlap = incremental_pairs([head, tail])
        self.assertEqual(overlap["paired_evaluations_pct"], 20)
        self.assertEqual(overlap["potentially_repeated_weights_pct"], 10)
        with self.assertRaisesRegex(ValueError, "prefix"):
            incremental_pairs([head, dict(tail, outputs=[(34, 0, [2, 1, 3]), (22, 0, [3, 4, 5])])])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            incremental_pairs([head, tail, dict(tail, pairs=4000)])

    def test_latency_guard_and_pooled_time(self):
        def row(name, rate, latency):
            return dict(variant=name, lanes=2, steps=64, tps=rate, elapsed_p95_ms=latency,
                        decode_s=128/rate, prefill=10, pairs=0, evaluations=100, major=0)
        base = [row(BASE, rate, 200) for rate in (9, 10, 15)]
        candidates = [row("a", 11, 220), row("b", 11, 200)]*3
        results = confirm(base+candidates)
        self.assertEqual(results[BASE]["median_tps"], 10)
        self.assertAlmostEqual(results[BASE]["pooled_tps"], 3/(1/9+1/10+1/15))
        self.assertFalse(results["a"]["passes_screen"])
        self.assertTrue(results["b"]["passes_screen"])
        with self.assertRaises(ValueError):
            confirm(base[:-1]+candidates)
