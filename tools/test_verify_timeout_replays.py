import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import verify_timeout_replays as vtr  # noqa: E402

ROOT = TOOLS_DIR.parent


def _fake_candidates():
    candidates = []
    seen = set()
    for entry in vtr.HISTORICAL_TIMEOUTS:
        if entry["disposition"] != "replay":
            continue
        coord = (entry["head_file"], entry["head_line"], entry["head_col"])
        if coord in seen:
            continue
        seen.add(coord)
        if coord == ("crates/inference/src/bin/bml-layer-worker.rs", 55, 49):
            for op in ("==", "<", ">="):
                candidates.append({
                    "name": f"{coord[0]}:{coord[1]}:{coord[2]}: replace > with {op} in main",
                    "file": coord[0],
                    "function": {"function_name": "main"},
                    "span": {"start": {"line": coord[1], "column": coord[2]}},
                })
        else:
            candidates.append({
                "name": f"{coord[0]}:{coord[1]}:{coord[2]}: synthetic mutant",
                "file": coord[0],
                "function": {"function_name": "fn_x"},
                "span": {"start": {"line": coord[1], "column": coord[2]}},
            })
    return candidates


class VerifyTimeoutReplaysTests(unittest.TestCase):
    def test_manifest_and_head_anchors_are_valid_offline(self):
        info = vtr.verify_manifest_and_anchors(ROOT)
        self.assertEqual(info["total_historical_timeouts"], 26)
        self.assertEqual(info["structurally_eliminated_count"], 4)
        self.assertEqual(info["replayed_entry_count"], 22)
        self.assertEqual(info["unique_replay_coordinates"], 21)
        self.assertTrue(info["anchors_verified"])

    def test_select_matching_candidates_maps_all_21_sites_and_rejects_worker_index_loop(self):
        cands = _fake_candidates()
        selected, coord_to_names = vtr.select_matching_candidates(cands)
        self.assertEqual(len(coord_to_names), 21)
        self.assertEqual(len(selected), 23)
        import re
        regex = vtr.build_exact_regex([m["name"] for m in selected])
        self.assertTrue(regex.startswith("^(?:") and regex.endswith(")$"))
        compiled = re.compile(regex)
        for m in selected:
            self.assertIsNotNone(compiled.search(m["name"]))
        self.assertIsNone(compiled.search("crates/api/src/main.rs:999:1: unrelated"))

        cands_with_regression = list(cands) + [{
            "name": "crates/worker/src/main.rs:167:19: replace += with -= in main",
            "file": "crates/worker/src/main.rs",
            "function": {"function_name": "main"},
            "span": {"start": {"line": 167, "column": 19}},
        }]
        with self.assertRaises(SystemExit):
            vtr.select_matching_candidates(cands_with_regression)

    def test_summarize_correspondence_passes_when_all_caught_and_flags_timeout(self):
        cands = _fake_candidates()
        selected, coord_to_names = vtr.select_matching_candidates(cands)
        selected_names = [m["name"] for m in selected]
        outcomes = {
            "outcomes": [{"scenario": "Baseline", "summary": "Success", "phase_results": []}] + [
                {
                    "scenario": {"Mutant": {"name": name}},
                    "summary": "CaughtMutant",
                    "phase_results": [
                        {"phase": "Build", "duration": 2.5},
                        {"phase": "Test", "duration": 4.25},
                    ],
                }
                for name in selected_names
            ]
        }
        report = vtr.summarize_correspondence(outcomes, selected_names, coord_to_names)
        self.assertTrue(report["all_26_historical_timeouts_resolved"])
        self.assertEqual(report["counts"], {"CaughtMutant": len(selected_names)})
        self.assertEqual(report["max_test_seconds"], 4.25)
        self.assertEqual(len(report["correspondence"]), 26)

        # Flip one outcome to Timeout -> must report unresolved!
        outcomes["outcomes"][1]["summary"] = "Timeout"
        failed = vtr.summarize_correspondence(outcomes, selected_names, coord_to_names)
        self.assertFalse(failed["all_26_historical_timeouts_resolved"])
        self.assertEqual(failed["counts"]["Timeout"], 1)


if __name__ == "__main__":
    unittest.main()
