"""Factorial diagnostic. Each comparison forces matching logical histories."""
from pathlib import Path
import json
import sys
if __package__:
    from .replay import compare_streams
else:
    from replay import compare_streams


def analyze(root):
    def compare(a,b,prompt):
        with (root/(a+".rp")).open("rb") as left,(root/(b+".rp")).open("rb") as right:
            data=compare_streams(left,right,prompt)
        rows=data.pop("rows")
        return dict(first=data["first_difference"],within_contract=data["output_parity"],
                    history=data["history_sha256"],input=data["input_sha256"],
                    max_error=max(row["max_abs_error"] for row in rows),
                    outside=sum(row["outside_tolerance"] for row in rows),
                    ids=[[row[side]["selected"] for row in rows] for side in ("control","candidate")],
                    logits=[[row[side]["logits_sha256"] for row in rows] for side in ("control","candidate")])
    results={}
    for p in (1,2):
        for x in ("on","off"):
            for width in (2,4):
                results[f"{x}-p{p}-b{width}"]=compare(f"{x}-{p}-1",f"{x}-1-{width}",p)
        for w in (1,2,4):
            key=f"{p if w==1 else 1}-{w}"
            results[f"switch-p{p}-b{w}"]=compare(f"on-{key}",f"off-{key}",p)
    return results


if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),indent=2,allow_nan=False))
