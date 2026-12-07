import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from bmlx_stage import Block, assemble, plan, route, run


class StageTest(unittest.TestCase):
    def test_router_ties_bias_and_input_width(self):
        order, logits = route([[1.], [2.], [0.]], [1., 0., 0.], [1.], 2)
        self.assertEqual((order, logits), ([0, 1], [2., 2., 0.]))
        with self.assertRaises(ValueError):
            route([[1.]], [0.], [], 1)

    def test_retries_reordering_and_barrier(self):
        a = Block(0, 1, 0, 29)
        b = Block(1, 3, 29, 63)
        expected = {"a": a, "b": b}
        left = ("a", ((0, 2.),))
        right = ("b", ((0, 3.), (1, -1.)))
        self.assertEqual(assemble(expected, [right, right, left], 2, 0, 2), [5., -1.])
        for bad in ([left], [right, left, ("a", ((0, 1.),))],
                    [left, ("b", ((0, 3.),))], [left, right, ("foreign", ())]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                assemble(expected, bad, 2, 0, 2)

    def test_dimensioned_plan_rejects_gap_and_oversize(self):
        entry = dict(first=0, groups=1, offset=0, length=29, tensor="w", expert=1, source="fixture")
        for invalid in ([entry], [entry, dict(entry, first=2)], [dict(entry, length=24577)], [dict(entry, groups_per_row=7)]):
            with self.assertRaises(ValueError):
                plan(invalid, 0, 2, "w", 1, 2)

    def test_stage_cli_selects_only_requested_expert(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = 2
            raw = struct.pack("<4sII", b"BMLX", 1, groups) + (bytes([0x91]*16) + bytes([128]))*groups
            (root / "blocks.bmlx").write_bytes(raw)
            selected = dict(tensor="w", expert=1, first=0, groups=groups, length=len(raw),
                            offset=0, source="fixture")
            other = dict(selected, expert=0, offset=99999)
            (root / "index.jsonl").write_text("\n".join(map(json.dumps, (other, selected))))
            vector = root / "x.json"
            vector.write_text(json.dumps([1., -2.] * 16))
            command = [sys.executable, str(Path(__file__).with_name("bmlx_stage.py")),
                       tmp, "w", str(vector), "--expert", "1", "--rows", "2"]
            self.assertEqual(json.loads(subprocess.check_output(command))["output"], [48., 48.])
            replay = run(root, "w", 1, [1., -2.]*16, 0, 2, 2, verify_delivery=True)
            self.assertEqual(replay["output"], [48., 48.])
            self.assertEqual(replay["retry_bytes"], len(raw))
            self.assertEqual(replay["max_replay_error"], 0.)
            record = struct.pack("<4sII", b"BMLX", 1, 1) + raw[12:29]
            (root / "blocks.bmlx").write_bytes(record * 3)
            entries = [dict(selected, first=i, offset=i*29, length=29, groups=1) for i in range(3)]
            (root / "index.jsonl").write_text("\n".join(map(json.dumps, entries)))
            grouped = run(root, "w", 1, [1., -2.]*16, 0, 3, 2, batch_size=2)
            self.assertEqual(grouped["output"], [48.] * 3)
            self.assertEqual([(b["blocks"], b["serialized_bytes"]) for b in grouped["batches"]],
                             [(2, 58), (1, 29)])
            self.assertEqual(grouped["header_bytes"] + grouped["valid_bytes"], 87)
            self.assertTrue(all(0 < b["elapsed_ns"] <= grouped["elapsed_ns"] for b in grouped["batches"]))
            (root / "index.jsonl").write_text(json.dumps(selected))
            (root / "blocks.bmlx").write_bytes(raw[:-1])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
