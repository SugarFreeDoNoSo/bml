import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from qwen4 import evidence as ev


class OhioControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = ev.audit()
        cls.plan = json.loads(ev.PLAN.read_text())

    def test_declarations_bind_both_arms(self):
        observations = self.report["identities"]
        self.assertTrue(ev.check_pair(self.plan, observations)["matched"])
        for path in ("revision", "model", "backend", "worker_sha256", "stage_sha256", "order",
                     "expert_bank", "topology.cut", "hardware.host", "policy.fixed",
                     "workload.prompts", "workload.measured", "status", "protocol"):
            with self.subTest(path=path):
                trial = copy.deepcopy(observations)
                target = trial["ids"]
                if "." in path:
                    target = target[path.split(".")[0]]
                key = path.split(".")[-1]
                if key == "prompts":
                    target[key][0]["input_tokens"] += 1
                else:
                    target[key] = "changed"
                result = ev.check_pair(self.plan, trial)
                self.assertFalse(result["matched"])
                self.assertEqual(result["mismatches"], ["ids."+path])
        self.assertFalse(ev.check_pair(self.plan, {"ids": observations["ids"]})["matched"])

    def test_coverage_bytes_and_rates(self):
        for name, alias, tps in (("logits", "control", 4.382502), ("ids", "graph", 4.483425)):
            rates = self.report["rates"][alias]
            self.assertEqual((rates["decode_tokens"], rates["output_ids"]), (384, 390))
            self.assertEqual(len(rates["trial_tps"]), 3)
            self.assertAlmostEqual(rates["decode_tps"], tps, places=6)
            channel = self.report["channels"][name]
            self.assertEqual(channel["all_output_ids"], 408)
            self.assertEqual(channel["rounds"], 232)
            self.assertEqual(channel["graph_rows"], 624)
            self.assertEqual(channel["expert_decode_bytes"], dict(request=455499552, reply=1010565120))
            self.assertEqual(channel["s3_bytes"], dict(graph=17998254080, experts=18120378496))
            ids = name == "ids"
            self.assertEqual(channel["peer_bytes"], dict(
                forward_residual=20447232, forward_headers=14848,
                return_logits=0 if ids else 619806720, return_ids=1632 if ids else 0,
                return_control=14880 if ids else 14848))

    def test_cross_stage_and_symmetric_corruption(self):
        for name, protocol in (("ids", 2), ("logits", 1)):
            a = (ev.ARCHIVE/f"{name}.txt").read_text()
            b = (ev.ARCHIVE/f"{name}-second.txt").read_text()
            changes = ["rounds=232", "residual=20447232", "cut=20", "parts=13", "requests=10067",
                       "ids=637,", "COMPLETE", "protocol=2" if protocol == 2 else "logits=619806720"]
            for field in changes:
                with self.subTest(protocol=protocol, field=field):
                    self.assertIn(field, b)
                    with self.assertRaises(ValueError):
                        ev.channels(a, b.replace(field, field+"1", 1), protocol)
            for field in ("rounds=232", "residual=20447232",
                          "id_bytes=1632" if protocol == 2 else "logits=619806720"):
                with self.assertRaises(ValueError):
                    ev.channels(a.replace(field, field+"1"), b.replace(field, field+"1"), protocol)
            with self.assertRaises(ValueError):
                ev.channels(a, b[:b.index("PEER")], protocol)

    def test_rewritten_archive_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"ids"
            shutil.copytree(ev.ARCHIVE, path)
            for f in path.glob("*.txt"):
                f.write_text(f.read_text().replace("ids=637,", "ids=638,"))
            with self.assertRaisesRegex(ValueError, "archive hash"):
                ev.audit(path)
