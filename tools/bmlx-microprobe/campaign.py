"""Single-use serial campaign. Default is an offline plan. See the admission runbook."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import statistics
import time

from offline import BLOCK, fixture, verify
from budget import bind_stack, claim, reconcile, reserve, verify_cleanup


def schedule():
    singles=[{"first":i,"count":1} for i in range(8)]
    grouped=[{"first":0,"count":8}]
    return (singles+grouped+grouped+singles)*2


def admit(record):
    now=datetime.now(timezone.utc).timestamp()
    deadline=datetime.fromisoformat(record["valid_until"])
    if deadline.tzinfo is None:
        raise ValueError("deadline lacks timezone")
    end=deadline.timestamp()
    if not 0 < end-now <= 900:
        raise ValueError("expired or excessive authorization window")
    arn=record["function_arn"]
    if not re.fullmatch(r"arn:aws:lambda:us-east-2:[0-9]{12}:function:bmlx-probe-[a-z0-9-]{1,40}",arn):
        raise ValueError("invalid temporary function ARN")
    spent,other,hold=[record[k] for k in ("billed_cents","other_reserved_cents","probe_reserved_cents")]
    cap=record.get("ceiling_cents")
    required=record.get("required_hold_cents")
    if any(type(v) is not int or v <= 0 for v in (cap,required)):
        raise ValueError("missing private spending limits")
    if (any(type(v) is not int or v<0 for v in (spent,other,hold))
            or hold!=required or spent+other+hold>cap or not record["reservation_id"]):
        raise ValueError("missing or invalid cumulative budget reservation")
    return arn,end


def campaign(record,ledger,invoke,rotate=None):
    arn,end=admit(record)
    expected=fixture()[1]
    # A dedicated directory per reservation must be retained even after failure.
    # mkdir is the cross-process single-use claim. An ambiguous invocation consumes its slot.
    ledger.mkdir()
    start=time.monotonic()
    for i,event in enumerate(schedule(),1):
        if i==10 and rotate is not None:
            rotate()
        if time.time()>=end or time.monotonic()-start>=600:
            raise ValueError("campaign deadline reached")
        path=ledger/f"{i:02d}.json"
        with path.open("x") as f:
            f.write(json.dumps({"attempt":i,"event":event,"reserved":record["reservation_id"]}))
            f.flush()
            os.fsync(f.fileno())
        tick=time.monotonic_ns()
        result=invoke(arn,event,ledger,i)
        elapsed=time.monotonic_ns()-tick
        verify(result,event,expected)
        (ledger/f"{i:02d}-result.json").write_text(json.dumps({"reply":result,"caller_ns":elapsed}))
    print(f"{len(schedule())} responses verified")


def manual(arn,event,ledger,i):
    output=ledger/f"{i:02d}-body.json"
    env=dict(os.environ,AWS_MAX_ATTEMPTS="1",AWS_RETRY_MODE="standard",AWS_PAGER="")
    cmd=["aws","lambda","invoke","--region","us-east-2","--function-name",arn,
         "--invocation-type","RequestResponse","--cli-binary-format","raw-in-base64-out",
         "--cli-connect-timeout","3","--cli-read-timeout","20","--payload",json.dumps(event),
         "--output","json",str(output)]
    ret=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=25,check=True)
    meta=json.loads(ret.stdout)
    if meta.get("FunctionError") or meta.get("StatusCode")!=200:
        raise RuntimeError("function failed; stop and reconcile")
    return json.loads(output.read_text())


def summary(ledger):
    buckets={}
    rounds=[]
    for n,event in enumerate(schedule(),1):
        sample=json.loads((ledger/f"{n:02d}-result.json").read_text())
        reply=sample["reply"]
        label=(event["count"],"first" if reply["first_in_process"] else "reused")
        buckets.setdefault(label,[]).append((reply["get_us"],reply["compute_us"],sample["caller_ns"]/1000))
        if (n-1)%9==0:
            rounds.append({"single_total_caller_us":0.,"group_caller_us":0.})
        key="single_total_caller_us" if event["count"]==1 else "group_caller_us"
        rounds[-1][key]+=sample["caller_ns"]/1000
    return {"classes":[{"blocks":k[0],"process":k[1],"samples":len(vals),
                        "median_get_us":statistics.median(v[0] for v in vals),
                        "median_compute_us":statistics.median(v[1] for v in vals),
                        "median_caller_us":statistics.median(v[2] for v in vals)}
                       for k,vals in buckets.items()], "equal_work":rounds}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--authorized-record",type=Path)
    mode.add_argument("--reserve",type=Path, help="reserve estimated costs before provisioning")
    mode.add_argument("--bind-stack", nargs=2, metavar=("RESERVATION_ID", "STACK_ARN"))
    mode.add_argument("--verify-cleanup", metavar="RESERVATION_ID")
    mode.add_argument("--reconcile", type=Path, help="final operator-verified billing statement JSON")
    p.add_argument("--budget-ledger",type=Path, help="operator's shared cumulative ledger")
    mode.add_argument("--summary",type=Path)
    mode.add_argument("--session-policy",type=Path)
    args=p.parse_args()
    if (args.bind_stack or args.verify_cleanup or args.reconcile) and args.budget_ledger is None:
        p.error("--budget-ledger is required")
    if args.bind_stack:
        bind_stack(args.budget_ledger, *args.bind_stack)
    elif args.verify_cleanup:
        print(json.dumps(verify_cleanup(args.budget_ledger, args.verify_cleanup)))
    elif args.reconcile:
        print(json.dumps(reconcile(args.budget_ledger, json.loads(args.reconcile.read_text()))))
    elif args.summary:
        print(json.dumps(summary(args.summary),indent=2))
    elif args.session_policy:
        record=json.loads(args.session_policy.read_text())
        arn,_=admit(record)
        print(json.dumps({"Version":"2012-10-17","Statement":[{"Effect":"Allow","Action":"lambda:InvokeFunction",
              "Resource":arn,"Condition":{"DateLessThan":{"aws:CurrentTime":record["valid_until"]}}}]},indent=2))
    elif args.authorized_record or args.reserve:
        if args.budget_ledger is None:
            p.error("--budget-ledger is required")
        rec=json.loads((args.authorized_record or args.reserve).read_text())
        if not re.fullmatch("[a-zA-Z0-9-]{1,64}",rec["reservation_id"]):
            raise ValueError("invalid reservation ID")
        admit(rec)
        if args.reserve:
            reserve(args.budget_ledger, rec)
            raise SystemExit(0)
        claim(args.budget_ledger, rec)
        def rotate():
            if input("Operator: update the same stack to epoch B, verify Active/Successful, then enter B: ") != "B":
                raise ValueError("epoch transition unconfirmed")
        campaign(rec,args.authorized_record.parent/("attempts-"+rec["reservation_id"]),manual,rotate)
    else:
        print(json.dumps({"region":"us-east-2","attempts":len(schedule()),"retry_limit":0,
                          "concurrency":1,"requested_bytes":sum(e["count"]*BLOCK for e in schedule()),
                          "events":schedule()}))
