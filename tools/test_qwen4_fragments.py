import unittest

from qwen4.fragment_probe import HEADER, analyze, decode, dictionary, encode, evaluate


class Fragments(unittest.TestCase):
    def test_one_magma_shared_roots(self):
        table = dictionary()
        roots, error = evaluate(table)
        self.assertEqual(roots, bytes(range(16)))
        self.assertLess(error, 1e-9)
        with self.assertRaises(ValueError):
            evaluate(table[:-1])
        with self.assertRaises(ValueError):
            evaluate(table[:1] + bytes([255]) + table[2:])

    def test_entropy_roundtrip(self):
        for original in [bytes(23040), bytes(range(256))*90, b'Qwen4', b'\xff']:
            payload = encode(original)
            self.assertEqual(decode(payload, len(original)), original)
            with self.assertRaises(ValueError):
                decode(payload + b'!', len(original))
            with self.assertRaises(ValueError):
                decode(bytes(32) + payload[32:], len(original))

    def test_headers_and_uncompressed_fallback(self):
        def record(key, data):
            return HEADER.pack(0x584c4d42, 2, 0, key, 12, 0, 20, len(data)) + data

        noisy = record(0, bytes(range(256))*90)
        flat = record(127, bytes(23040))
        data = analyze(noisy + flat)
        self.assertEqual(data['original'], len(noisy) + len(flat))
        self.assertEqual(data['rans_smaller_frames'], 1)
        self.assertEqual(data['eml_packed'] - data['original'], len(dictionary()))
        self.assertEqual(data['eml_rans'] - data['rans'], len(dictionary()))
        self.assertEqual(analyze(noisy)['rans'], len(noisy))
        for invalid in [noisy + noisy, flat[:-1], b'', bytes(len(flat))]:
            with self.assertRaises(ValueError):
                analyze(invalid)
