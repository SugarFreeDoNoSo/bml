import hashlib
import struct
import tempfile
import unittest
from unittest.mock import patch

from compare_bmlx_expert_layout import Reader, load_expert


class LayoutTest(unittest.TestCase):
    def test_projection_boundary_and_corrupt_tail(self):
        desc = {}
        buf = bytearray()
        for name in ("gate_up_proj", "down_proj"):
            record = struct.pack("<4sII",b"BMLX",1,1) + bytes([0x12]*16+[127])
            plane = record*9 + bytes(2)
            desc[name] = dict(offset=len(buf),groups=[1]*9,size=len(plane),
                              sha256=hashlib.sha256(plane).hexdigest())
            buf.extend(plane)
        with tempfile.TemporaryFile() as f, patch("compare_bmlx_expert_layout.ROWS",
                                                   {"gate_up_proj":1,"down_proj":1}):
            f.write(buf)
            f.flush()
            for mode, calls in (("batch",4),("expert",1)):
                r = Reader(f)
                packed = load_expert(r,desc,mode)
                self.assertEqual((r.calls,r.size),(calls,len(buf)))
                self.assertEqual(bytes(packed["down_proj"][0][-1][1]),record)
            f.seek(-1,2)
            f.write(b"x")
            f.flush()
            with self.assertRaisesRegex(ValueError,"bytes changed"):
                load_expert(Reader(f),desc,"expert")
