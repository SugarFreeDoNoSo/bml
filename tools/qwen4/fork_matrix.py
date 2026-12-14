"""Compare independent contexts on a shared resident bank with one wall clock."""
from pathlib import Path
import json
import re

if __package__:
    from . import replay, service_report, service_matrix, suite_report, profile_report
    from .validate import records, require
else:
    import replay, service_report, service_matrix, suite_report, profile_report
    from validate import records, require


def prepare(root, sustained=False):
    index, arrivals = service_matrix.prepare(root)
    cases = [["probe-"+mode] for mode in ("full","auxiliary","selective","slot","neighbor")]
    cases += [["profile"],["closed"]]
    # Sequential and replicated paths serve the same requests. Assignment
    # is immutable by prompt. Both replicas use the original arrival round.
    for key, prompts, threads in (("serial",[1,2],4),("one",[1],2),("two",[2],2)):
        (root/key).write_text(f"1 2 64 8 {threads} 0\n" +
                              "".join(f"0 {p} 24 -1 tenant\n" for p in prompts))
    cases.extend([["serial"],["one","two"]])
    # Keep errors in optional snapshot experiments separate from base service.
    files = Path(index[1:]).read_text().splitlines()
    base = root/"arrivals"
    base.write_text("\n".join(files[:12])+"\n")
    cases.append(["@"+str(base)])
    cases.extend([[p] for p in files[12:]])
    for budget in (0,32,128,512):
        test = root/f"private-{budget}"
        test.write_text(f"2 4 64 8 4 {budget}\n0 1 16 -1 a\n0 1 16 12 a\n"
                        "0 2 4 -1 b\n0 3 2 -1 b\n0 1 4 -1 a\n")
        cases.append([str(test)])
    if sustained:
        cases += [["fixed"],["natural"]]
    path = root/"schedule"
    path.write_text("".join(" ".join(group)+"\n" for group in cases))
    return dict(BMLX_FORK_TEST=str(path),BMLX_FIXED="1"),cases,arrivals


def stage_times(path):
    lines = path.read_text().splitlines()
    profile = profile_report.summarize(lines)
    groups = []
    marks = []
    for line in lines:
        cols = line.split()
        if cols[0]=="OP":
            if len(cols)==8 and re.fullmatch("l_last-[0-9]+",cols[7]):
                require(int(cols[7][7:])==len(marks), "layer order")
                marks.append(float(cols[5]))
        elif cols[0]=="BATCH":
            a,b = map(float,cols[4:6])
            require(len(marks)==40,"unattributed layer")
            groups.append(dict(step=int(cols[6]), rows=int(cols[7]), total=b-a,
                               stage1={k:marks[k-1]-a for k in (16,20,24)}))
            marks = []
    require(not marks and len(groups)==len(profile["batches"]), "layer groups")
    return dict(groups=groups, ops=profile["by_op_s"], uncovered=profile["uncovered_s"])


def finish(root, log, cases, upload):
    rows = records(log,"REPLICAS")
    require(len(rows)==len(cases),"incomplete fork results")
    result = {}
    for i,(row,group) in enumerate(zip(rows,cases,strict=True)):
        require(int(row["group"])==i and int(row["n"])==len(group),"group order")
        report = dict(wall=float(row["seconds"]), ok=int(row["ok"])==1, name=[Path(s).name for s in group])
        result[i] = report
        outputs = []
        for j in range(len(group)):
            path=root/f"fork-{i}-{j}.log"
            if path.exists():
                upload(path.name,path.read_bytes())
                outputs.append(path.read_text())
        if not report["ok"]:
            continue
        require(len(outputs)==len(group) and all(x.strip().endswith("COMPLETE") for x in outputs),
                "incomplete child")
        try:
            if i in (1,2,3,4) and result[0]["ok"]:
                report["parity"] = []
                for prompt in ([1] if i==4 else [1,2]):
                    with (root/"probe-full.rp").open("rb") as a, (root/(group[0]+".rp")).open("rb") as b:
                        diff = replay.compare_streams(a,b,prompt)
                    upload(f"parity-{i}-{prompt}.json",json.dumps(diff,allow_nan=False).encode())
                    report["parity"].append(diff["first_difference"])
            if i==5:
                report["cuts"] = stage_times(root/"layer-ops")
            elif i==6 or group[0] in ("fixed","natural"):
                parent = log.split("REPLICAS ")[0]
                peer, = [line for line in log.splitlines() if line.startswith("PEER ")]
                merged = parent+outputs[0].removesuffix("COMPLETE\n")+peer+"\nCOMPLETE\n"
                report["cohorts"] = suite_report.summarize_suite(merged)
            elif i>=7:
                report["service"] = [service_report.parse(t) for t in outputs]
        except (ValueError,KeyError,OSError) as exc:
            report.update(ok=False, failure=str(exc))
    return result
