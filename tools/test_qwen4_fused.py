import json
import unittest

from qwen4.fused_report import counters, full, micro
from qwen4.l1_bench import CONTROL, fusion_schedule


EVIDENCE = CONTROL.parents[2]/"qwen4-fused-simd/evidence"


def fixture():
    """Artificial fixed-length records for exercising the validator only."""
    pin = json.loads(CONTROL.read_text())["invariants"]
    parent = (CONTROL.parent/"timed-4.txt").read_text().split("KERNEL ")[0]
    parent += "PEER rounds=0 residual=0 logits=0 ids=0 id_bytes=0 ack_stats_bytes=0\nCOMPLETE\n"
    lines = ["FUSED_TEST mixed=0 sizes=8 equal=1", "FUSED_TEST mixed=1 sizes=8 equal=1",
             "FUSED_DISPATCH threads=4 rows=11 equal=1", "PARENT "+json.dumps(parent),
             "a"*64+"  bmlx-stage", "b"*64+"  bmlx-dag", pin["expert_bank"]+"  model/experts/manifest.json",
             pin["dag_sha256"]+"  model/graph.dag", pin["tokenizer_container_sha256"]+"  model/core.bmlx"]
    for i, job in enumerate(fusion_schedule()):
        _, cap, mode, lanes, steps = job.split("-")
        n, s = int(lanes), int(steps)
        tokens = s*n
        child = [f"KERNEL select=portable share_input={int(mode != 'base')}",
                 f"BEGIN id=0 first=1 lanes={n} steps={s} chunk=8 reuse=1 threads=4 grouped=1 fixed=1"]
        if mode != "base":
            for phase, total in (("prefill", n*8*320), ("decode", tokens*320)):
                serial = mode == "serial"
                work = f"{total//4},"*4
                hist = f"0,{total//2},"+"0,"*6
                child.append(f"FUSION phase={phase} cap={cap} serial={int(serial)} work={work} "
                             f"evaluations={total} fused={0 if serial else total} "
                             f"passes={total if serial else total//2} groups={hist}")
        child.append(f"MEASURE id=0 prompt={n*8} prefill_s=2 decode_n={tokens} rounds={s} full={s} "
                     "decode_s=10 p50_s=0.1 p95_s=0.2 moe_s=0 cpu_s=32 major=0 rss_kib=100 "
                     "avoided=0 requests=0 calls="+f"{(n*8+tokens)*80},"*4)
        for slot in range(n):
            child.append(f"LANE id=0 prompt_id={slot+1} input=8 masked=0 eog=0 ids="+"3,"*(s+1))
        child.extend(f"PMU event={event} available=0 error=1" for event in ("read_l1d", "read_l2", "read_llc"))
        status = f"REPLICAS group={i} n=1 seconds=13 ok=1"
        lines.append("TRIAL "+json.dumps(dict(i=i, job=job, status=status,
                                               log="\n".join(child)+"\nCOMPLETE\n")))
    return "\n".join(lines)


class FusedChecks(unittest.TestCase):
    def test_reproduce_published_ohio(self):
        log = (EVIDENCE/"ohio.txt").read_text()
        result = full(log)
        self.assertEqual(result, json.loads((EVIDENCE/"ohio.json").read_text()))
        self.assertEqual((result["trials"], result["checked_ids"]), (30, 3708))
        run = json.loads((EVIDENCE/"execution.json").read_text())
        self.assertIn(f"BOOT {run['commit']}", log.splitlines())
        self.assertEqual((run["exit"], run["region"], run["vcpu"]), (0, "us-east-2", 4))
        self.assertLess(run["rate_usd_hour"], 5)
        raw = [json.loads(x[6:]) for x in log.splitlines() if x.startswith("TRIAL ")]
        baseline = CONTROL.parents[2]/"qwen4-l1-simd/evidence/trials.jsonl"
        previous = json.loads(baseline.read_text().splitlines()[30])
        self.assertEqual(previous["job"], "l1-0-base-0-2-64")
        self.assertEqual(raw[1]["job"], "fuse-0-base-2-64")
        def outputs(trial):
            return [line.split(" ids=")[1] for line in trial["log"].splitlines()
                    if line.startswith("LANE ")]
        self.assertEqual(outputs(previous), outputs(raw[1]))
        seconds = run["seconds_pull_to_stop"] + run["previous_attempt"]["seconds_pull_to_stop"]
        self.assertEqual(round(seconds*run["rate_usd_hour"]/3600, 5), run["total_estimate_usd"])

    def test_measured_micro(self):
        log = (EVIDENCE/"native.txt").read_text()
        observed = micro(log)
        self.assertEqual(observed, json.loads((EVIDENCE/"native.json").read_text()))
        self.assertEqual(set(observed["groups"]), {"2", "4", "8"})
        with self.assertRaises(ValueError):
            micro(log.replace("rep=0", "rep=7", 1))
        with self.assertRaises(ValueError):
            micro(log.replace("checksum=", "checksum=0x1p+10 unused=", 1))

    def test_panel(self):
        result = full(fixture())
        self.assertEqual(result["trials"], 30)
        self.assertEqual(result["checked_ids"], 3708)
        for stats in result["comparison"].values():
            self.assertEqual(stats["saved_passes"], 20480)
            self.assertFalse(stats["passes_screen"])

    def test_incomplete_or_wrong_coverage(self):
        lines = fixture()
        for key, value in (("passes=20480", "passes=20479"),
                           ("threads=4 grouped", "threads=2 grouped"),
                           ("FUSION phase=decode", "FUSION phase=prefill"),
                           ("fused=40960", "fused=0"), ("ok=1", "ok=0")):
            self.assertIn(key, lines)
            with self.subTest(field=key), self.assertRaises(ValueError):
                full(lines.replace(key, value))
        with self.assertRaises(ValueError):
            full(lines.rsplit("\n", 1)[0])

    def test_reject_mismatched_output(self):
        with self.assertRaisesRegex(ValueError, "ID or mask"):
            full(fixture().replace("ids=3,"+"3,"*64, "ids=4,"+"3,"*64, 1))

    def test_missing_counter_is_not_zero(self):
        lines = "\n".join(f"PMU event=retired_l{i} available=1 raw=0 enabled=1 running=1"
                          for i in (1, 2, 3))
        self.assertEqual(len(counters(lines)), 3)
        with self.assertRaises(ValueError):
            counters(lines.replace("running=1", "running=0"))
        with self.assertRaises(ValueError):
            counters(lines.replace("available=1", "available=0 error=1"))
