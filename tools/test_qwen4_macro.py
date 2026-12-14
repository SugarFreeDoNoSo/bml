import json
import math
from pathlib import Path
import random
import struct
import unittest

from qwen4 import macro_residual as macro
from qwen4 import macro_archive


class Macro(unittest.TestCase):
    def test_recorded_program_and_verified_archive(self):
        root = Path(__file__).resolve().parents[1] / "openspec/changes/qwen4-bmlx-16/long"
        study = json.loads((root / "macro.json").read_text())
        archive = json.loads((root / "archive.json").read_text())
        self.assertEqual(study["program_hex"], macro.program().hex())
        self.assertEqual(len(study["matrices"]), 12)
        self.assertEqual({(r["layer"], r["projection"]) for r in study["matrices"]},
                         {(layer, k) for layer in (0, 13, 26, 39) for k in range(3)})
        self.assertEqual(archive["input_sha256"], study["sample_sha256"])
        self.assertEqual(archive["input_sha256"], archive["restored_sha256"])
        totals = study["bytes_and_counts"]
        self.assertEqual(totals["eml_with_program"], archive["archive_bytes"])
        self.assertEqual(totals["eml"]+len(macro.program()), totals["eml_with_program"])
        for key in ("raw", "rans", "split", "eml", "ratio", "frames"):
            self.assertEqual(totals[key], sum(r[key] for r in study["matrices"]))

    def setUp(self):
        self.dag = macro.parse_program(macro.program())

    def test_symbolic_generator(self):
        rng = random.Random(91)
        for _ in range(256):
            a, b = 2**rng.uniform(-18, -5), 2**rng.uniform(-18, -5)
            m, s = rng.randrange(64), rng.randrange(64)
            val = macro.evaluate(self.dag, a, m, b, s)
            ref = a*m/(b*s) if s else 0.
            self.assertTrue(math.isclose(val, ref, rel_tol=1e-7, abs_tol=1e-8))
        self.assertEqual(macro.evaluate(self.dag, 1, 0, 1, 1), 0)
        for invalid in (math.nan, math.inf, -1):
            with self.assertRaises(ValueError):
                macro.evaluate(self.dag, 1, 1, invalid, 1)
        with self.assertRaises(ValueError):
            macro.parse_program(macro.program()[:-1])
        with self.assertRaises(ValueError):
            macro.parse_program(bytes([1, 5, 5, 0]))

    def test_distinct_centers_and_wrap(self):
        # scale 1 throughout, minima 1..8. The residual of zero wraps mod 16.
        meta = struct.pack("<ee", 1, 1) + bytes([1]*4 + [1, 2, 3, 4, 81, 97, 113, 129])
        self.assertEqual(macro.centers(meta, self.dag), list(range(1, 9)))
        delta = macro.transform(bytes(128), meta, self.dag)
        self.assertEqual(delta, b'\xef'*32 + b'\xcd'*32 + b'\xab'*32 + b'\x89'*32)
        self.assertEqual(macro.transform(delta, meta, self.dag, inverse=True), bytes(128))
        # Upper two bits of both groups of nibbles are in the first eight bytes.
        meta = meta[:4] + bytes([0x41]*4 + [0xc1]*4 + [0x31]*4)
        self.assertEqual(macro.centers(meta, self.dag), [1]*4 + [3]*4)

    def test_real_layout_exact_restoration(self):
        rng = random.Random(24)
        for data in [
            (struct.pack("<ee", .003, .012) + bytes([17]*12) + bytes([0x44]*128))*168,
            b''.join(struct.pack("<ee", .003, .012) + rng.randbytes(140) for _ in range(168)),
        ]:
            meta, codes = macro.split(data)
            self.assertEqual(macro.join(meta, codes), data)
            for mode in range(3):
                tag, enc = macro.pack_frame(data, mode, self.dag)
                self.assertLessEqual(len(enc), len(data))
                self.assertEqual(macro.unpack_frame(tag, enc, len(data), self.dag), data)
                with self.assertRaises((ValueError, struct.error)):
                    macro.unpack_frame(tag, enc[:-1], len(data), self.dag)
        with self.assertRaises(ValueError):
            list(macro.matrices(bytes(32)))
        with self.assertRaises(ValueError):
            macro.split(bytes(145))

    def test_physical_macro_header(self):
        n = 4096*144
        record = macro.HEADER.pack(0x584c4d42, 2, 2, 39*256, 12, 0, 2048, n)+bytes(n)
        self.assertEqual(len(list(macro.matrices(record))), 1)
        for invalid in (record[:-1], record+record, b''):
            with self.assertRaises(ValueError):
                list(macro.matrices(invalid))

    def test_serialized_macro_matches_original(self):
        header = macro.HEADER.pack(0x584c4d42, 2, 0, 0, 12, 0, 512, 4096*144)
        block = struct.pack("<ee", .003, .012) + bytes([17]*12) + bytes([0x44]*128)
        data = header + block*4096
        encoded = macro_archive.pack(data)
        self.assertLess(len(encoded), len(data))
        self.assertEqual(macro_archive.unpack(encoded), data)
        offset = len(macro.program())
        edited = bytearray(encoded)
        edited[offset+20] = 1
        for bad in (encoded[:-1], edited, encoded[:offset], encoded+encoded[offset:],
                    bytes([255])+encoded[1:]):
            with self.assertRaises(ValueError):
                macro_archive.unpack(bad)
