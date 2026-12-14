"""Correlate a grouped diagnostic with workers without comparing host clocks."""
from collections import Counter
import gzip
import json
import math
import sys
from pathlib import Path
if __package__:
    from .validate import require
    from .profile_report import summarize
else:
    from validate import require
    from profile_report import summarize


def events(lines, name):
    footer = False
    for line in lines:
        require(not footer, "trailing event")
        parts = line.split()
        if parts == ["COMPLETE"]:
            footer = True
        else:
            require(len(parts)==11 and parts[0]==name, "invalid event")
            yield parts[1:]
    require(footer, "missing footer")


def combine(graph, dispatch, workers):
    nodes = len(workers)
    require(nodes in (4,16), "worker count")
    by_id, summaries = {}, []
    for owner, lines in enumerate(workers):
        work = send = end = cpu = 0.
        count = last = minor = major = peak = 0
        for fields in events(lines, "EVAL"):
            node, seq, key = map(int,fields[:3])
            a, b, c = map(float,fields[3:6])
            require(owner==node==key%nodes and 0<=key<10240 and seq>last and seq not in by_id, "worker slot")
            require(end<=a<=b<=c<math.inf, "worker clock")
            faults, hard, rss = map(int,fields[6:9])
            used = float(fields[9])
            require(minor<=faults and major<=hard and peak<=rss and cpu<=used<math.inf,"worker resources")
            minor,major,peak,cpu = faults,hard,rss,used
            by_id[seq] = (node,key//256)
            work += b-a
            send += c-b
            last,end = seq,c
            count += 1
        summaries.append(dict(owner=owner, rows=count, work_s=work, send_s=send, cpu_total_s=cpu,
                              minor=minor, major=major, peak_kib=peak))
    seq, previous = 1, 0.
    wait, active, maximum = [], [], []
    outgoing = incoming = 0
    layers = [0.]*40
    for fields in events(dispatch, "GROUP"):
        base, layer, n, fanout, largest, sent, back = map(int,fields[:7])
        start, dispatched, end = map(float,fields[7:])
        require(base==seq and 0<=layer<40 and n in (1,2) and
                previous<=start<=dispatched<=end<math.inf, "dispatch order")
        owners = Counter()
        unique = set()
        for i in range(n*8):
            node, actual = by_id.pop(seq)
            require(actual==layer, "wrong route layer")
            owners[node] += 1
            unique.add((node,i//8))
            seq += 1
        require(fanout==len(owners) and largest==max(owners.values()), "owner load")
        require(back==8224*8*n and sent-32*fanout-8*8*n in (8192*len(unique),2336*len(unique)), "bytes")
        outgoing += sent
        incoming += back
        previous = end
        wait.append(end-dispatched)
        active.append(fanout)
        maximum.append(largest)
        layers[layer] += end-start
    require(wait and not by_id and graph["batches"][-1]["sequence"]==seq-1, "coverage")
    def stats(values):
        return dict(mean=sum(values)/len(values), p95=sorted(values)[math.ceil(.95*len(values))-1],
                    maximum=max(values))
    return dict(nodes=nodes,groups=len(wait), evaluations=seq-1, sent=outgoing, received=incoming,
                owners=stats(active), largest_owner=stats(maximum), reply_wait_s=stats(wait),
                dispatch_by_layer_s=layers, workers=summaries, graph_s=graph["batch_s"],
                uncovered_s=graph["uncovered_s"],ops_s=graph["by_op_s"])


if __name__=="__main__":
    folder = Path(sys.argv[1])
    with (folder/"ops").open() as stream:
        graph = summarize(stream)
    traces = [gzip.decompress((folder/f"worker-events.{i}.gz").read_bytes()).decode().splitlines()
              for i in range(int(sys.argv[2]))]
    print(json.dumps(combine(graph,(folder/"network").read_text().splitlines(),traces),allow_nan=False))
