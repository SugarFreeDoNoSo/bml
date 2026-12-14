"""Compare paired Qwen4 suite logs. Case zero warms both models."""
import argparse
import json
from pathlib import Path

if __package__:
    from .suite_report import summarize_suite
    from .validate import records, require
else:
    from suite_report import summarize_suite
    from validate import records, require


def compare(control, graph):
    for key in ("S3", "PROMPT", "BEGIN", "LANE"):
        left = records(control, key)
        require(left and left == records(graph, key), f"mismatch in {key}")
    result = {}
    for label, log in (("control", control), ("graph", graph)):
        cases = summarize_suite(log)
        require(len(cases) >= 2, "missing warm measurement")
        trials = cases[1:]
        steps = sum(sum(case["steps_per_lane"]) for case in trials)
        outputs = sum(len(case["steps_per_lane"]) for case in trials)
        seconds = sum(case["decode_s"] for case in trials)
        prompt = sum(case["prefill_s"] for case in trials)
        result[label] = dict(decode_tokens=steps, output_ids=steps+outputs,
                             decode_s=seconds, prefill_s=prompt, decode_tps=steps/seconds,
                             including_prefill_tps=(steps+outputs)/(seconds+prompt),
                             moe_fraction=sum(c["decode_s"]*c["moe_fraction"] for c in trials)/seconds,
                             trial_tps=[c["aggregate_tps"] for c in trials])
    result["delta_pct"] = 100*(result["graph"]["decode_tps"]/result["control"]["decode_tps"]-1)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.control.read_text(), args.graph.read_text()), indent=2))
