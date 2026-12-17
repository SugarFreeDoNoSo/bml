"""Small, model-free tests of publication, verification and reuse."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generar as bank


class Publication(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.model = self.root / "model"
        self.model.mkdir()
        self.folder = self.model / bank.FOLDER
        inputs = []
        for i in range(3):
            path = self.model / f"part-{i}.gguf"
            path.write_bytes(bytes([i]) * 16)
            inputs.append((path.name, bank.digest(path)))
        pins = self.root / "weights.sha256"
        pins.write_text("".join(f"{sha}  {name}\n" for name, sha in inputs), "ascii")
        stack.enter_context(patch.object(bank.native, "MODEL", pins))
        stack.enter_context(patch.multiple(bank, HERE=self.root, INPUTS=inputs, BUNDLE_BYTES=96,
                                           PLAN_BYTES=128, TOTAL=80*96))
        (self.root / "bmlx-compile-win.exe").touch()
        self.compile = stack.enter_context(patch.object(bank.subprocess, "run", side_effect=self.fake_compiler))
        stack.enter_context(patch.object(bank.shutil, "disk_usage",
                                         return_value=type("Space", (), {"free": 3 << 30})))

    def fake_compiler(self, argv, cwd, check):
        folder = cwd / argv[1]
        self.assertTrue(check and not self.folder.exists())
        self.assertEqual(list(folder.iterdir()), [])
        for i, name in enumerate(bank.BUNDLES):
            h = bank.native.HEADER.pack(bank.native.MAGIC, 2, 8, i % 16, 0, 0, 1, 64)
            (folder / name).write_bytes(h + bytes([i]) * 64)
        (folder / "plan.l1").write_bytes(bytes(128))

    def test_repeat_does_not_require_compiler_or_write(self):
        bank.generate(self.root)
        before = {p: bank.stamp(p) for p in self.folder.iterdir()}
        (self.root / "bmlx-compile-win.exe").unlink()
        self.assertEqual(bank.generate(self.root), self.folder)
        self.assertEqual(bank.generate(self.root, full=True), self.folder)
        self.assertEqual(self.compile.call_count, 1)
        self.assertEqual(before, {p: bank.stamp(p) for p in self.folder.iterdir()})

    def test_corrupt_index_is_not_replaced(self):
        bank.generate(self.root)
        (self.folder / "plan.l1").write_bytes(b"x" * 128)
        with self.assertRaisesRegex(ValueError, "plan.l1"):
            bank.generate(self.root)
        self.assertEqual(self.compile.call_count, 1)
        self.assertEqual((self.folder / "plan.l1").read_bytes(), b"x" * 128)

    def test_missing_bundle_and_changed_source_rejected(self):
        bank.generate(self.root)
        (self.folder / bank.BUNDLES[-1]).unlink()
        with self.assertRaisesRegex(ValueError, "inventario"):
            bank.generate(self.root)
        (self.model / "part-0.gguf").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "GGUF"):
            bank.generate(self.root)
        self.compile.assert_called_once()

    def test_full_check_detects_payload_change_with_preserved_time(self):
        bank.generate(self.root)
        path = self.folder / bank.BUNDLES[7]
        s = path.stat()
        path.write_bytes(path.read_bytes()[:-1] + b"!")
        os.utime(path, ns=(s.st_atime_ns, s.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            bank.generate(self.root, full=True)
        self.compile.assert_called_once()

    def test_failed_build_only_removes_own_staging(self):
        other = self.model / ("." + bank.FOLDER + ".building-existing")
        other.mkdir()
        marker = other / "keep"
        marker.write_bytes(b"ok")
        self.compile.side_effect = subprocess.CalledProcessError(1, "test")
        with self.assertRaises(subprocess.CalledProcessError):
            bank.generate(self.root)
        self.assertFalse(self.folder.exists())
        self.assertEqual(list(self.model.glob(".*.building-*")), [other])
        self.assertEqual(marker.read_bytes(), b"ok")

    def test_mismatched_source_and_verify_only_do_not_compile(self):
        with self.assertRaises(ValueError):
            bank.generate(self.root, full=True)
        (self.model / "part-2.gguf").write_bytes(b"!")
        with self.assertRaisesRegex(ValueError, "GGUF modificado"):
            bank.generate(self.root)
        self.compile.assert_not_called()

    def test_manifest_and_lock_tampering(self):
        bank.generate(self.root)
        (self.folder / "manifest.json").write_text("{}", "ascii")
        with self.assertRaisesRegex(ValueError, "manifest digest"):
            bank.generate(self.root)
        (self.folder / "bank.json").write_text("{}", "ascii")
        with self.assertRaisesRegex(ValueError, "bank.json"):
            bank.generate(self.root)


if __name__ == "__main__":
    unittest.main()
