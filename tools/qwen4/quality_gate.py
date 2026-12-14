"""Reject incomplete, repetitive, mismatched and unreviewed continuations."""
import hashlib
import json
import sys
from pathlib import Path
if __package__:
    from .suite_report import summarize_suite
    from .validate import records, numbers, require
else:
    from suite_report import summarize_suite
    from validate import records, numbers, require


def repeated(ids, width=16):
    windows = [tuple(ids[i:i+width]) for i in range(len(ids)-width+1)]
    return 1-len(set(windows))/len(windows) if windows else None


def assess(log, cost, reviews):
    require(0 <= cost < float("inf"), "invalid cost")
    cases = summarize_suite(log)
    answers = []
    for line in records(log,"LANE"):
        trial, prompt = int(line["id"]),int(line["prompt_id"])
        ids = numbers(line["ids"])
        data = json.dumps(ids,separators=(",",":")).encode()
        digest = hashlib.sha256(data).hexdigest()
        grade = reviews.get(digest,{})
        repetition = repeated(ids)
        failures = []
        if repetition is not None and repetition > .05:
            failures.append("repetition")
        for check in ("language","relevance","coherence","ending","parity"):
            if grade.get(check) is not True:
                failures.append(check)
        case = cases[trial]
        windows = case.get("windows", [])
        tail = sum(case["steps_per_lane"])-sum(w["tokens"] for w in windows)
        remainder = case["decode_s"]-sum(w["seconds"] for w in windows)
        require(tail>=0 and (not tail or remainder>0), "partial window")
        answers.append(dict(window_count=len(windows), remaining_batch_tokens=tail,
            remaining_batch_s=remainder if tail else None,trial=trial,prompt=prompt,sha256=digest,tokens=len(ids),
            natural=not case["fixed"], masked=int(line.get("masked",0)), eog=bool(int(line["eog"])),
            repetition=repetition,failed_or_unreviewed=failures,accepted=not failures))
    good = sum(int(a["accepted"]) for a in answers)
    return dict(answers=answers,accepted=good,usd=cost,usd_per_accepted=cost/good if good else None)


if __name__=="__main__":
    print(json.dumps(assess(Path(sys.argv[1]).read_text(),float(sys.argv[2]),
                            json.loads(Path(sys.argv[3]).read_bytes())),indent=2,allow_nan=False))
