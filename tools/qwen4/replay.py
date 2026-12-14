"""Prepare forced inputs and compare two BMLXRP1 streams, one vector at a time."""
import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .suite_report import summarize_suite
    from .validate import numbers, records, require, single
else:
    from suite_report import summarize_suite
    from validate import numbers, records, require, single


def prepare(log, case, steps):
    cases = summarize_suite(log)
    require(0 <= case < len(cases), "unknown source case")
    cfg = cases[case]
    require(1 <= steps <= min(cfg["steps_per_lane"]), "insufficient common history")
    vocab = int(single(log, "PROMPT")["vocab"])
    rows = [f'BMLXH1 {vocab} {steps} {cfg["first"]} {cfg["lanes"]}']
    for lane in records(log, "LANE"):
        if int(lane["id"]) == case:
            # The first prediction follows prefill. The final one is never fed.
            history = numbers(lane["ids"])[:steps]
            rows.append(" ".join(map(str, [lane["prompt_id"], *history])))
    return "\n".join(rows)+"\n"


def line(stream, tag):
    data = stream.readline(1 << 20)
    fields = data.split()
    require(data.endswith(b"\n") and fields and fields[0] == tag.encode(), f"expected {tag}")
    return [int(i) for i in fields[1:]]


def header(stream):
    n, fixed, first, lanes, steps, chunk = line(stream, "BMLXRP1")
    require(2 <= n <= 1 << 20 and fixed in (0, 1) and 1 <= lanes <= 4 and
            0 <= first <= 5-lanes and 1 <= steps <= 2048 and 1 <= chunk <= 32,
            "invalid replay dimensions")
    eog = line(stream, "EOG")
    require(sorted(set(eog)) == eog and all(0 <= i < n for i in eog)
            and n-len(eog) >= 2, "invalid EOG mask")
    prompts = {}
    for p in range(first, first+lanes):
        pid, *tokens = line(stream, "INPUT")
        hid, *history = line(stream, "HISTORY")
        require(p == pid == hid and 1 <= len(tokens) <= 128 and len(history) == steps and
                all(0 <= i < n for i in tokens+history) and not set(history).intersection(eog),
                "invalid prompt or forced history")
        prompts[p] = dict(tokens=tokens, history=history)
    return dict(vocab=n, fixed=fixed, steps=steps, chunk=chunk, eog=eog, prompts=prompts)


def frames(stream, meta, target):
    import numpy as np

    n = meta["vocab"]
    for step in range(meta["steps"]+1):
        for slot, (prompt, data) in enumerate(meta["prompts"].items()):
            pid, k, row, fed, choice, size = line(stream, "ROW")
            expected_row = slot if step else (len(data["tokens"])-1) % meta["chunk"]
            previous = data["history"][step-1] if step else -1
            require((pid, k, row, fed) == (prompt, step, expected_row, previous)
                    and 0 <= size <= 512, "row identity")
            raw = stream.read(4*n)
            piece = stream.read(size)
            require(len(raw) == 4*n and len(piece) == size, "truncated replay row")
            scores = np.frombuffer(raw, dtype="<f4")
            require(np.isfinite(scores).all(), "non-finite scores")
            natural = int(scores.argmax())
            eligible = scores.copy()
            eligible[meta["eog"]] = -np.inf
            masked = int(eligible.argmax())
            require(choice == (masked if meta["fixed"] else natural), "inconsistent selection")
            if prompt != target:
                continue
            if not meta["fixed"]:
                eligible = scores.copy()
            eligible[choice] = -np.inf
            runner = int(eligible.argmax())
            best, second = float(scores[choice]), float(scores[runner])
            obs = dict(row=row, slot=slot, natural=natural, masked=masked, selected=choice,
                       top_two=[[choice, best], [runner, second]], margin=best-second,
                       logits_sha256=hashlib.sha256(raw).hexdigest(),
                       piece_sha256=hashlib.sha256(piece).hexdigest())
            yield obs, scores.astype(np.float64)
    require(stream.readline(10) == b"COMPLETE\n" and not stream.read(1), "invalid replay footer")


def token_hash(ids):
    return hashlib.sha256(" ".join(map(str, ids)).encode("ascii")).hexdigest()


def compare_streams(left, right, prompt):
    import numpy as np

    a, b = header(left), header(right)
    for k in ("vocab", "fixed", "steps", "eog"):
        require(a[k] == b[k], f"unmatched {k}")
    require(prompt in a["prompts"] and prompt in b["prompts"], "missing target")
    target = a["prompts"][prompt]
    require(target == b["prompts"][prompt], "unmatched target input or history")
    rows = []
    first = dict(logits=None, tolerance=None, natural=None, masked=None, selected=None, piece=None)
    # strict iteration consumes both footers, including non-target rows after the last target.
    pairs = zip(frames(left, a, prompt), frames(right, b, prompt), strict=True)
    for step, ((x, ref), (y, test)) in enumerate(pairs):
        error = np.abs(ref-test)
        outside = int(np.count_nonzero(error > .001 + .01*np.abs(ref)))
        for field in first:
            if field == "tolerance":
                changed = outside > 0
            else:
                key = field+"_sha256" if field in ("logits", "piece") else field
                changed = x[key] != y[key]
            if changed and first[field] is None:
                first[field] = step
        rows.append(dict(step=step, position=len(target["tokens"])-1+step,
                         forced_id=target["history"][step-1] if step else None,
                         control=x, candidate=y, max_abs_error=float(error.max()),
                         max_error_id=int(error.argmax()), outside_tolerance=outside))
    return dict(prompt=prompt, fixed=bool(a["fixed"]), vocab=a["vocab"], eog=a["eog"],
                input_sha256=token_hash(target["tokens"]), history_sha256=token_hash(target["history"]),
                cohorts=[list(m["prompts"]) for m in (a, b)], chunks=[a["chunk"], b["chunk"]],
                inputs=[{pid: dict(input_sha256=token_hash(d["tokens"]),
                                   history_sha256=token_hash(d["history"]))
                         for pid, d in m["prompts"].items()} for m in (a, b)],
                first_difference=first, first_layer="unresolved", routing="unobserved",
                output_parity=all(first[k] is None for k in ("tolerance", "selected", "piece")),
                rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("trace", type=Path)
    make.add_argument("history", type=Path)
    make.add_argument("--case", type=int, required=True)
    make.add_argument("--steps", type=int, required=True)
    diff = sub.add_parser("compare")
    diff.add_argument("control", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--prompt", type=int, required=True)
    args = cli.parse_args()
    try:
        if args.action == "prepare":
            history = prepare(args.trace.read_text(), args.case, args.steps)
            with args.history.open("x") as out:
                out.write(history)
            return 0
        with args.control.open("rb") as left, args.candidate.open("rb") as right:
            result = compare_streams(left, right, args.prompt)
        print(json.dumps(result, indent=2, allow_nan=False))
        return int(not result["output_parity"])
    except (ValueError, KeyError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
