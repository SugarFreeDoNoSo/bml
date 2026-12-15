"""Verify long-run accounting without network access or a model."""
import json
import unittest
from unittest.mock import patch

from qwen4 import long_bench as bench, long_report


class LongWorkers(unittest.TestCase):
    def test_equal_cpus(self):
        self.assertEqual(bench.plan(4), ((1, 1), (1, 2), (1, 4), (2, 4), (4, 4)))
        self.assertEqual(bench.plan(8), ((2, 2), (2, 4), (2, 8), (4, 8), (8, 8)))
        with self.assertRaises(ValueError):
            bench.plan(12)
        self.assertEqual(bench.plan(16), ((4, 4), (4, 8), (4, 16), (8, 16), (16, 16)))
        self.assertEqual(sum(n*bench.STEPS for w, n in bench.plan(16)), 1_920_000)
        for workers, requests in bench.plan(16):
            self.assertEqual(workers*(16//workers), 16)
            self.assertEqual(workers*(requests//workers), requests)

    def test_overlapping_wall_time(self):
        bins = list(bench.windows([[1, 2, 3], [1.5, 4, 6]], 2, size=1))
        self.assertEqual([b["tokens"] for b in bins], [4, 4])
        self.assertEqual([b["seconds"] for b in bins], [2, 3])
        self.assertEqual(bins[1]["ms"], [2000, 2500])
        self.assertEqual(bins[1]["active"], 1)
        with self.assertRaises(ValueError):
            list(bench.windows([[1, 2, 3], [1, 2]], 1))

    def test_validate_worker_logs(self):
        with patch.object(bench, "BUDGET", 16), patch.object(bench, "STEPS", 32), patch.object(bench, "emit") as emit:
            logs = []
            for i in range(4):
                logs.append([f"PIN rank={i} cpus={4*i},{4*i+1},{4*i+2},{4*i+3},",
                             "KERNEL select=portable share_input=1",
                             f"BEGIN first={i+1} lanes=1 threads=4 steps=32 fixed=1",
                             f"ORIGIN {100+i/10}",
                             "LAP 32 "+" ".join(str(k+1) for k in range(32)),
                             "FUSION phase=decode cap=4 serial=0 work=10240, evaluations=10240 fused=0 passes=10240",
                             "MEASURE decode_n=32 rounds=32 full=32 decode_s=32 prefill_s=3 cpu_s=80 major=0 rss_kib=1",
                             f"LANE prompt_id={i+1} input=3 masked=1 eog=0 ids="+"1,"*33, "COMPLETE"])
            bench.finish(0, 4, 4, logs, {})
            self.assertEqual(emit.call_args.kwargs["seconds"], 32.3)
            self.assertEqual(emit.call_args.kwargs["tokens"], 128)
            for row, value in [(0, "PIN rank=1 cpus=0,1,2,3,"), (4, "LAP 32 10"),
                               (7, "LANE prompt_id=2 input=3 masked=0 eog=0 ids=2,"), (8, "FAILED")]:
                with self.subTest(row=row), self.assertRaises(ValueError):
                    bad = [list(log) for log in logs]
                    bad[1][row] = value
                    bench.finish(0, 4, 4, bad, {})

    def test_compare_same_prompt_only(self):
        data = {}
        with patch.object(bench, "STEPS", 2):
            line = "LANE prompt_id=1 input=3 masked=0 eog=0 ids=7,8,"
            first = bench.identity(line+"4,", 1, data)
            later = bench.identity(line+"6,", 1, data)
            self.assertIsNone(first[5])
            self.assertEqual(later[5], 2)
            self.assertNotEqual(first[6], later[6])

    def test_fail_corrupt_lap(self):
        for last in ("nan", "0", "31", "inf"):
            with self.assertRaises(ValueError):
                bench.clock(["ORIGIN 10", "LAP 32 "+" ".join(map(str, range(1, 32)))+" "+last])

    def test_report_requires_complete_panel(self):
        jobs = bench.plan(4)
        data = [("PLAN", dict(jobs=jobs, budget=4, cpus=list(range(4)), rounds=32000))]
        for i, (n, req) in enumerate(jobs):
            ranks = [[list(range(j*4//n, (j+1)*4//n)), 0, 3, 3200, 3000, 0, 1024, 0, 10240000]
                     for j in range(n)]
            ids = [[j+1, 4, 0, 10, 3200, None, "a"*64] for j in range(req)]
            bins = [dict(seconds=100, tokens=req*1000, active=n, ms=[98, 112]) for _ in range(32)]
            data.extend([("WORKERS", dict(group=i, rows=ranks)),
                         ("OUTPUTS", dict(group=i, rows=ids)),
                         ("WINDOWS", dict(group=i, rows=bins)),
                         ("TOTAL", dict(group=i, workers=n, requests=req, tokens=req*32000,
                                        tps=req*10, seconds=3200, ms=[98, 112]))])

        def logs(events):
            return "\n".join(k+" "+json.dumps(v) for k, v in events)

        self.assertEqual(long_report.report(logs(data))[-1]["quarters"], [40]*4)
        for subset in (data[:-1], data+data[-1:], data[1:]):
            with self.assertRaises(ValueError):
                long_report.report(logs(subset))
        bins[-1]["seconds"] = 99
        with self.assertRaises(ValueError):
            long_report.report(logs(data))
