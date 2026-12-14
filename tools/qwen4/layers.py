"""Compare routed experts and layer residuals for one forced-history prompt."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
if __package__:
    from .validate import require
else:
    from validate import require


def frames(stream, prompt, steps, start=0, stop=40):
    for step in range(steps+1):
        for layer in range(start, stop):
            for op, dtype, size in (("X", "<i4", 8), ("T", "<f4", 8192)):
                fields = stream.readline(80).split()
                require(len(fields) == 5 and fields[0] == op.encode()
                        and list(map(int, fields[1:4])) == [prompt, step, layer]
                        and 0 <= int(fields[4]) < 32, "layer order")
                raw = stream.read(size*4)
                require(len(raw) == size*4, "short layer tensor")
                data = np.frombuffer(raw, dtype=dtype)
                if op == "X":
                    require(len(set(data)) == 8 and data.min() >= 0 and data.max() < 256,
                            "invalid route")
                else:
                    require(np.isfinite(data).all(), "non-finite residual")
                yield step, layer, op, int(fields[4]), data
    require(stream.read(10) == b"COMPLETE\n", "invalid layer footer")


def compare(left, right, prompt, steps, start=0, stop=40):
    require(0 <= prompt <= 4 and 0 <= start < stop <= 40 and 1 <= steps <= 2048, "range")
    obs = [dict(step=i, first_residual=None, first_route=None, outside_tolerance=None,
                changed_routes=0, changed_residuals=0) for i in range(steps+1)]
    a, b = (frames(s, prompt, steps, start, stop) for s in (left, right))
    for (step, layer, op, i, x), (_, _, _, j, y) in zip(a, b, strict=True):
        if x.tobytes() == y.tobytes():
            continue
        item = obs[step]
        if op == "X":
            item["changed_routes"] += 1
            if item["first_route"] is None:
                item["first_route"] = dict(layer=layer, rows=[i,j], ids=[x.tolist(),y.tolist()])
        else:
            item["changed_residuals"] += 1
            error = np.abs(x.astype(float)-y)
            if item["first_residual"] is None:
                item["first_residual"] = dict(layer=layer, rows=[i,j], maximum=float(error.max()),
                                              index=int(error.argmax()),
                                              sha256=[hashlib.sha256(v).hexdigest() for v in (x,y)])
            if item["outside_tolerance"] is None and np.any(error > .001+.01*np.abs(x.astype(float))):
                item["outside_tolerance"] = layer
    return obs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("left", type=Path)
    cli.add_argument("right", type=Path)
    cli.add_argument("--prompt", required=True, type=int)
    cli.add_argument("--steps", required=True, type=int)
    args = cli.parse_args()
    with args.left.open("rb") as a, args.right.open("rb") as b:
        print(json.dumps(compare(a, b, args.prompt, args.steps), indent=2, allow_nan=False))
