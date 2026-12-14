"""Fail-closed hourly limits and paired inference for independent deployments."""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import random
import statistics

if __package__:
    from .validate import require
else:
    from validate import require

CATEGORIES = {"compute", "disk", "ip", "storage", "requests", "transfer", "auxiliary"}


def budget(plan):
    require(plan["region"] == "us-east-2" and plan["eligible"] is True and
            plan["quota_verified"] is True and plan["prices_as_of"], "unverified launch")
    require(set(plan["hourly"]) == CATEGORIES, "missing cost category")
    def amount(v):
        n = Decimal(str(v))
        require(n.is_finite() and n >= 0, "invalid amount")
        return n
    ttl = amount(plan["deadline_s"])
    require(ttl > 0 and plan["inventory"] and len(set(plan["inventory"])) == len(plan["inventory"]),
            "missing deadline or ownership")
    rate = sum(amount(v) for v in plan["hourly"].values())
    require(0 < rate <= 5, "hourly ceiling")
    upper = rate*ttl/3600 + amount(plan["one_time"])
    require(upper <= amount(plan["remaining"]), "campaign budget")
    return dict(hourly=str(rate), upper=str(upper))


def closed(plan, receipts):
    return (len(receipts) == len(plan["inventory"]) and
            {r["id"] for r in receipts} == set(plan["inventory"]) and
            all(r["state"] == "removed" and r["verified"] is True for r in receipts))


def rates(trials):
    require(len(trials) == 3, "three warm trials required")
    n = seconds = pre = first = 0
    for case in trials:
        require(all(type(case[k]) is int and case[k] > 0 for k in ("decode", "first"))
                and all(0 < case[k] < math.inf for k in ("decode_s","prefill_s")), "bad observation")
        n += case["decode"]
        seconds += case["decode_s"]
        first += case["first"]
        pre += case["prefill_s"]
    return dict(tps=n/seconds, all_tps=(n+first)/(seconds+pre))


def pairs(series, planned=5, seed=17):
    require(type(planned) is int and planned >= 5, "sample size")
    ids, ratios, issues = set(), [], []
    rejected = False
    for index, pair in enumerate(series):
        try:
            require(pair["order"] == ("AB" if index%2 == 0 else "BA"), "order")
            require(pair["matched"] is True and pair["complete"] is True, "unmatched or incomplete")
            for key in ("A","B"):
                obs = pair[key]
                require(obs["deployment"] and obs["deployment"] not in ids, "reused deployment")
                ids.add(obs["deployment"])
                if obs["parity"] is not True or not 0 < obs["p95"] < math.inf:
                    rejected = True
                    raise ValueError("quality or latency")
            a,b = pair["A"],pair["B"]
            require([(r["decode"],r["first"]) for r in a["warm"]] ==
                    [(r["decode"],r["first"]) for r in b["warm"]], "coverage mismatch")
            if b["p95"] > 1.05*a["p95"]:
                rejected = True
                raise ValueError("p95 regression")
            ratios.append(rates(b["warm"])["tps"]/rates(a["warm"])["tps"])
        except (KeyError, ValueError, TypeError) as e:
            issues.append(dict(index=index, reason=str(e)))
    result = dict(planned=planned, ratios=ratios, excluded=issues, seed=seed,
                  decision="reject" if rejected else "inconclusive")
    if not issues and len(ratios) == planned:
        rng = random.Random(seed)
        samples = sorted(statistics.mean(rng.choices(ratios,k=planned)) for _ in range(10000))
        result.update(mean=statistics.mean(ratios), ci95=[samples[249],samples[9749]])
        if samples[249] >= 1.05:
            result["decision"] = "eligible"
        elif samples[9749] < 1.05:
            result["decision"] = "reject"
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["budget","pairs"])
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    print(json.dumps(dict(pairs=pairs, budget=budget)[args.action](json.loads(args.report.read_text())),
                     indent=2, allow_nan=False))
