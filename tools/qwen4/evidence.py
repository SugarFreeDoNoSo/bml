"""Offline audit of the paired Ohio stage builds. No model or AWS access."""
import hashlib
import json
import re
from pathlib import Path

if __package__:
    from .compare_full import compare
    from .suite_report import summarize_suite
    from .validate import records, require, single
else:
    from compare_full import compare
    from suite_report import summarize_suite
    from validate import records, require, single

HERE = Path(__file__).resolve().parent
CHANGES = HERE.parents[1]/"openspec/changes"
PLAN = CHANGES/"optimize-qwen4-bmlx/evidence/ohio-control.json"
ARCHIVE = CHANGES/"qwen4-bmlx-16/ids"


def differences(expected, actual, key=""):
    if isinstance(expected, dict) and isinstance(actual, dict):
        for name in sorted(expected.keys() | actual.keys()):
            path = f"{key}.{name}" if key else name
            if name not in expected or name not in actual:
                yield path
            else:
                yield from differences(expected[name], actual[name], path)
    elif type(actual) is not type(expected) or actual != expected:
        yield key


def check_pair(plan, observations):
    """Only the declared build, protocol and order may differ between these arms."""
    expected = {name: dict(**plan["invariants"], **arm, status="complete")
                for name, arm in plan["arms"].items()}
    errors = list(differences(expected, observations))
    return dict(matched=not errors, mismatches=errors)


def identity(meta, name, primary):
    versions, hashes = meta["versions"], meta["sha256"]
    config = records(primary, "BEGIN")
    require(len(config) == 4, "Ohio trial inventory")
    start = config[0]
    lanes = records(primary, "LANE")[:2]
    source = (HERE/"suite.hpp").read_text().split(" prompts={", 1)[1].split("};", 1)[0]
    prompts = re.findall(r'^    "(.*)",?$', source, re.M)
    require(len(prompts) == 5, "prompt source")
    inputs = []
    for lane in lanes:
        index = int(lane["prompt_id"])
        require(0 <= index < len(prompts), "prompt ID")
        inputs.append(dict(id=index, input_tokens=int(lane["input"]),
                           utf8_sha256=hashlib.sha256(prompts[index].encode()).hexdigest()))
    schedule = [int(c["steps"]) for c in config]
    dag = single(primary, "DAG")
    order = [r["name"] for r in meta["runs"]].index(name)
    tasks = meta["runs"][order]["tasks"]
    require(len(tasks) == 4 and all(t["exit"] == 0 and t["state"] == "STOPPED"
                                    for t in tasks), "worker exits")
    # The archived logs did not record ISA, a separate tokenizer digest or
    # tokenized input arrays. Use the containing image and pinned prompt source.
    return dict(model=versions["model"], backend=versions["backend"],
                source_sha256=[s.split()[0] for s in (HERE/"weights.sha256").read_text().splitlines()],
                tokenizer_container_sha256=hashes["core.bmlx"], dag_sha256=hashes["graph.dag"],
                graph_release=Path(meta["deployment"]["manifest"][1]).stem,
                expert_bank=single(primary, "S3")["manifest"], worker_sha256=hashes["worker"],
                hardware=dict(region=meta["region"], host=meta["host_type"], host_vcpu=2,
                              task_cpu=meta["task_cpu"], task_memory_mib=meta["task_memory_mib"],
                              isa="unrecorded"),
                topology=dict(workers=int(single(primary, "RESIDENT")["nodes"]),
                              threads_per_worker=int(records(primary, "WORKER")[0]["threads"]),
                              stages=2, cut=int(dag["cut"]), graph_threads=int(start["threads"]),
                              wait="blocking"),
                policy=dict(greedy="lowest-id", fixed=int(start["fixed"]),
                            vocab=int(single(primary, "PROMPT")["vocab"])),
                workload=dict(prompts=inputs,
                              chunk=int(start["chunk"]), reuse=int(start["reuse"]),
                              grouped=int(start["grouped"]), warmup=schedule[:1], measured=schedule[1:]),
                order=order+1, protocol=int(dag.get("protocol", 1)), revision=versions[name],
                stage_sha256=hashes["stage-new" if name == "ids" else "stage-old"],
                status="complete")


def channels(primary, secondary, protocol):
    """Reconstruct application bytes. Peer spans all trials, TCP only warm decode."""
    cases = summarize_suite(primary)
    require(protocol in (1, 2) and len(cases) == 4, "protocol or schedule")
    for key in ("PROMPT", "BEGIN", "LANE", "PEER"):
        require(records(primary, key) == records(secondary, key), f"stage mismatch in {key}")
    first = records(primary, "MEASURE")
    second = records(secondary, "MEASURE")
    require(len(first) == len(second), "missing stage measurement")
    for a, b in zip(first, second):
        for key in ("id", "prompt", "decode_n", "rounds", "full", "avoided", "requests", "calls"):
            require(a[key] == b[key], f"stage mismatch in {key}")
    graph_bytes = 0
    for stage, log in enumerate((primary, secondary), 1):
        require(log.splitlines()[-1] == "COMPLETE", "unfinished stage")
        dag = dict(stage=str(stage), ops="243", cut="20")
        if protocol == 2:
            dag["protocol"] = "2"
        require(single(log, "DAG") == dag, "stage identity")
        fetch = single(log, "GRAPH_GET")
        parts = (55, 13)[stage-1]
        size = int(fetch["bytes"])
        require(int(fetch["stage"]) == stage and int(fetch["parts"]) == parts
                and size == (14508593152, 3489660928)[stage-1], "graph inventory")
        graph_bytes += size
    for i, c in enumerate(cases):
        require((c["first"], c["lanes"], c["chunk"], c["threads"], c["reuse"],
                 c["grouped"], c["fixed"], c["steps"]) == (1, 2, 8, 2, 1, 1, 1, 64 if i else 8),
                "unexpected Ohio workload")
    lengths = [int(l["input"]) for l in records(primary, "LANE")]
    require(lengths == [34, 22]*4, "prompt lengths")
    rounds = sum((n+7)//8 for n in lengths) + sum(max(c["steps_per_lane"]) for c in cases)
    decode = sum(sum(c["steps_per_lane"]) for c in cases)
    outputs = decode + len(lengths)
    rows = sum(lengths) + decode
    vocab = int(single(primary, "PROMPT")["vocab"])
    require(rounds == 232 and outputs == 408 and vocab == 248320, "Ohio coverage")
    residual = rows*2048*4*4
    control = rounds*64
    logits = rows*vocab*4 if protocol == 1 else 0
    ids = 4*outputs if protocol == 2 else 0
    expected = dict(rounds=rounds, residual=residual, logits=logits)
    if protocol == 2:
        control += len(lengths)*4
        expected.update(ids=outputs, id_bytes=ids, ack_stats_bytes=control)
    require({k: int(v) for k, v in single(primary, "PEER").items()} == expected,
            "peer byte accounting")
    warm = cases[1:]
    return dict(all_output_ids=outputs, rounds=rounds, graph_rows=rows,
                peer_bytes=dict(forward_residual=residual, forward_headers=rounds*64,
                                return_logits=logits, return_ids=ids, return_control=control),
                expert_decode_bytes=dict(request=sum(c["request_bytes"] for c in warm),
                                         reply=sum(c["evaluations"] for c in warm)*(8192+32)),
                s3_bytes=dict(graph=graph_bytes, experts=int(single(primary, "S3")["bytes"])))


def audit(archive=ARCHIVE):
    plan = json.loads(PLAN.read_text())
    for file, digest in plan["files"].items():
        require(hashlib.sha256((archive/file).read_bytes()).hexdigest() == digest,
                f"archive hash mismatch in {file}")
    meta = json.loads((archive/"ohio.json").read_text())
    require(hashlib.sha256((archive.parent/"dag/graph.dag").read_bytes()).hexdigest() ==
            meta["sha256"]["graph.dag"], "graph digest")
    logs = {name: (archive/f"{name}.txt").read_text() for name in plan["arms"]}
    identities = {name: identity(meta, name, log) for name, log in logs.items()}
    match = check_pair(plan, identities)
    require(match["matched"], f"unmatched: {match['mismatches']}")
    traffic = {name: channels(log, (archive/f"{name}-second.txt").read_text(),
                              identities[name]["protocol"]) for name, log in logs.items()}
    rates = compare(logs["logits"], logs["ids"])
    require(rates == json.loads((archive/"comparison.json").read_text())["same_host"],
            "published rates")
    return dict(series=plan["series"], intervention=plan["intervention"],
                status="historical-exploratory", identities=identities, channels=traffic,
                rates=rates, **match)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
