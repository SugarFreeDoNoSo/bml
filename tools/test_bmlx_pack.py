import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).with_name("bmlx_pack.py")


class PackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "fixture.safetensors"
        self.output = Path(tmp.name) / "pack"
        n = 3200
        self.blocks = bytes(i % 251 for i in range(16 * n))
        self.scales = bytes(i % 127 for i in range(n))
        header = json.dumps({
            "p_blocks": dict(dtype="U8", shape=[2, 1, 1600, 16], data_offsets=[0, n*16]),
            "p_scales": dict(dtype="U8", shape=[2, 1, 1600], data_offsets=[n*16, n*17]),
        }).encode()
        header += b" " * (-len(header) % 8)
        self.source.write_bytes(struct.pack("<Q", len(header)) + header + self.blocks + self.scales)

    def invoke(self, count):
        return subprocess.run([sys.executable, str(CLI), str(self.source), "p", str(self.output),
                               "--expert", "1", "--first", "3", "--count", str(count)],
                              capture_output=True)

    def test_indexed_ranges(self):
        result = self.invoke(1500)
        self.assertEqual(result.returncode, 0, result.stderr)
        entries = [json.loads(line) for line in (self.output / "index.jsonl").read_text().splitlines()]
        self.assertEqual(len(entries), 2)
        cursor = 3
        with (self.output / "blocks.bmlx").open("rb") as stream:
            for entry in entries:
                self.assertEqual(entry["offset"], stream.tell())
                self.assertEqual(entry["first"], cursor)
                self.assertLessEqual(entry["length"], 24 * 1024)
                block = stream.read(entry["length"])
                magic, version, n = struct.unpack_from("<4sII", block)
                self.assertEqual((magic, version, n), (b"BMLX", 1, entry["groups"]))
                start = 1600 + cursor
                expected = b"".join(self.blocks[g*16:(g+1)*16] + self.scales[g:g+1]
                                    for g in range(start, start+n))
                self.assertEqual(block[12:], expected)
                cursor += n
            self.assertEqual(stream.read(1), b"")
        self.assertEqual(cursor, 1503)

    def test_rejects_cross_expert_range(self):
        self.assertNotEqual(self.invoke(1600).returncode, 0)
        self.assertFalse(self.output.exists())

    def test_rejects_truncated_source(self):
        self.source.write_bytes(self.source.read_bytes()[:-1])
        self.assertNotEqual(self.invoke(1).returncode, 0)
        self.assertFalse(self.output.exists())
