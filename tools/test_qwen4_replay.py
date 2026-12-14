from io import BytesIO
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from qwen4.evidence import ARCHIVE, HERE
from qwen4.replay import compare_streams, prepare
from qwen4.suite_report import summarize_suite
from qwen4.validate import numbers, records


class History(unittest.TestCase):
    def test_first_natural_discrepancies_identify_replay_targets(self):
        trace = (ARCHIVE.parent/"concurrency/suite.txt").read_text()
        outputs = {(int(lane["id"]), int(lane["prompt_id"])): numbers(lane["ids"])
                   for lane in records(trace, "LANE")}
        for prompt, single, expected in ((1, 8, (7, 885, 34704)), (2, 5, (3, 188208, 198848))):
            for batch in (9, 10):
                pairs = zip(outputs[single, prompt], outputs[batch, prompt])
                first = next((k, x, y) for k, (x, y) in enumerate(pairs) if x != y)
                self.assertEqual(first, expected)

    def test_prepares_common_prefix_from_recorded_lanes(self):
        log = (ARCHIVE.parent/"concurrency/suite.txt").read_text()
        rows = prepare(log, 10, 128).splitlines()
        self.assertEqual(rows[0], "BMLXH1 248320 128 1 4")
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(len(row.split()) == 129 for row in rows[1:]))
        self.assertTrue(rows[1].startswith("1 637 12371 1649 "))
        for case, steps in ((10, 129), (-1, 8), (11, 1), (1, 0)):
            with self.assertRaises(ValueError):
                prepare(log, case, steps)
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            summarize_suite("REPLAY diagnostic=1\n"+log)


def compare(a, b, prompt=2):
    return compare_streams(BytesIO(a), BytesIO(b), prompt)


@unittest.skipUnless(shutil.which("g++"), "C++17 compiler required for suite integration")
class ForcedSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name).resolve()
        cls.exe = cls.folder/"test-replay"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        HERE/"test_replay.cpp", "-o", cls.exe], check=True, timeout=60)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=self.folder)
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.history = self.work/"history"
        self.history.write_text("BMLXH1 8 3 1 4\n1 1 2 3\n2 2 3 4\n3 3 4 5\n4 4 5 6\n")

    def run_suite(self, name, lanes=1, fail=None, **settings):
        path = self.work/name
        env = {key: val for key, val in os.environ.items() if not key.startswith("BMLX_")}
        env.update(BMLX_CASES=f"{2 if lanes == 1 else 1} {lanes} 3 2 1 2 1",
                   BMLX_REPLAY=str(self.history), BMLX_REPLAY_DUMP=str(path))
        env.update(settings)
        p = subprocess.run([self.exe], cwd=self.work, env=env, capture_output=True,
                           text=True, timeout=5)
        if fail:
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn(fail, p.stderr)
            return
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("REPLAY diagnostic=1", p.stdout)
        self.assertNotIn("MEASURE", p.stdout)
        self.assertNotIn("LANE", p.stdout)
        self.assertFalse(list(self.work.glob("text-*")))
        return path.read_bytes()

    def test_changed_winner_within_tolerance_preserves_following_inputs(self):
        a = self.run_suite("a")
        b = self.run_suite("b", 4, SHIFT="1")
        report = compare(a, b)
        self.assertFalse(report["output_parity"])
        self.assertEqual(report["first_difference"], dict(
            logits=1, tolerance=None, natural=1, masked=1, selected=1, piece=1))
        rows = report["rows"]
        self.assertEqual([r["forced_id"] for r in rows], [None, 2, 3, 4])
        self.assertEqual([r["position"] for r in rows], [2, 3, 4, 5])
        self.assertEqual(rows[0]["control"]["selected"], 7)  # natural EOG still followed by replay
        self.assertEqual(rows[1]["control"]["top_two"], [[0, 2.0], [1, 2.0]])
        self.assertAlmostEqual(rows[1]["candidate"]["margin"], .01, places=6)
        self.assertEqual(rows[1]["candidate"]["row"], 1)
        self.assertEqual(rows[1]["control"]["row"], 0)
        self.assertEqual(rows[2]["max_abs_error"], 0)

    def test_fixed_eog_tie_and_batch_widths(self):
        a = self.run_suite("a", BMLX_FIXED="1")
        for lanes in (1, 2, 4):
            b = self.run_suite(str(lanes), lanes, BMLX_FIXED="1")
            report = compare(a, b)
            self.assertTrue(report["output_parity"])
            self.assertTrue(all(i is None for i in report["first_difference"].values()))
            obs = report["rows"][0]["candidate"]
            self.assertEqual((obs["natural"], obs["masked"], obs["selected"]), (7, 0, 0))
            self.assertEqual(obs["margin"], 0)

    def test_invalid_input_and_dumps(self):
        a = self.run_suite("a")
        self.run_suite("a", fail="exclusive")
        self.run_suite("bad", fail="nonfinite", NAN_SCORE="1")
        self.run_suite("raw", fail="raw logit", BMLX_LOGIT_DUMP="mixed")
        self.run_suite("cases", fail="one explicit", BMLX_CASES="2 1 3 2 1 2;2 1 3 2 1 2")
        old = self.history.read_text()
        for change, reason in ((old[:-3], "forced token"), (old+"extra", "trailing replay"),
                               (old.replace("2 2 3 4", "2 7 3 4"), "forced token"),
                               (old.replace("2 2 3 4", "2 8 3 4"), "forced token"),
                               (old.replace("2 2 3 4", "3 2 3 4"), "prompt order")):
            self.history.write_text(change)
            self.run_suite("invalid", fail=reason)
        self.assertEqual((self.work/"a").read_bytes(), a)

    def test_rejects_mismatched_or_incomplete_rows(self):
        a = self.run_suite("a")
        b = self.run_suite("b", 4)
        fixed = self.run_suite("fixed", BMLX_FIXED="1")
        offset = a.index(b"\n", a.index(b"ROW "))+1
        for damaged in (a[:-1], b[:-10], b+b"trailing", fixed,
                        a.replace(b"HISTORY 2 2", b"HISTORY 2 3"),
                        a.replace(b"INPUT 2 2", b"INPUT 2 3"),
                        a.replace(b"ROW 2 0 0", b"ROW 2 0 1"),
                        a.replace(b"ROW 2 1 0 2 0", b"ROW 2 1 0 2 1"),
                        a[:offset]+struct.pack("<f", float("nan"))+a[offset+4:]):
            self.assertNotEqual(damaged, a)
            with self.assertRaises(ValueError):
                compare(a, damaged)
        with self.assertRaisesRegex(ValueError, "missing target"):
            compare(a, b, 1)

    def test_unchanged_choice_is_insufficient(self):
        a = self.run_suite("a")
        offset = a.index(b"\n", a.index(b"ROW "))+1
        b = a[:offset]+struct.pack("<f", 1.5)+a[offset+4:]
        report = compare(a, b)
        self.assertEqual(report["first_difference"]["tolerance"], 0)
        self.assertIsNone(report["first_difference"]["selected"])
        self.assertFalse(report["output_parity"])
        piece = offset + 8*4
        report = compare(a, a[:piece]+b"z"+a[piece+1:])
        self.assertEqual(report["first_difference"]["piece"], 0)
        self.assertFalse(report["output_parity"])
