"""Audit the original measurement logs. Rates use wall time, without the prefill token."""
from pathlib import Path
import csv, json, math, sys
from collections import defaultdict
from statistics import median

def read(tag):
    return [json.loads(s) for s in Path(tag+'.jsonl').read_text().splitlines() if s.strip()]

def save(tag,rows):
    with open(tag+'.csv','w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,list(rows[0]),delimiter=';')
        w.writeheader()
        for r in rows:
            w.writerow({k:("%.6f"%v).replace('.',',') if type(v)==float else v for k,v in r.items()})
    print(json.dumps(rows,indent=1))

def panel(tag):
    trials=read(tag)
    warm=trials[0]
    assert warm['rep']==0
    config=Path(tag+'.cmdline.txt').read_text().split()
    threads,lanes,steps,reps=map(int,config[2:6])
    modes=config[6:]
    assert len(trials)==1+reps*len(modes)
    assert len(warm['ids'])==lanes and all(len(seq)==steps+1 for seq in warm['ids'])
    by=defaultdict(list)
    for row in trials:
        assert row['model']==warm['model'] and row['variant'] in modes
        assert row['threads']==threads and row['lanes']==lanes and row['steps']==steps
        assert math.isclose(row['tps'],steps*lanes/row['decode_s'],rel_tol=1e-7)
        assert row['ids']==warm['ids'],(tag,row['variant'],row['rep'],'ID mismatch')
        if row['variant']!='stock':
            n=lanes*steps
            if row['model']=='Qwen4':
                assert row['calls']==n*40*8
                dots=row['calls']*(2048+512*2)
            else:
                assert row['calls']==n*64*(5120+17408*2)
                dots=row['calls']
            if row['variant']!='base':
                assert row['avx2_rows']+row['ggml_rows']==dots
                if 'avx2' in row['variant']:assert row['avx2_rows']>0
        if row['rep']:by[row['variant']].append(row)
    def med(mode,key):return median(t[key] for t in by[mode])
    control=med('base','tps')
    result=[]
    for mode in modes:
        rows=by[mode]
        assert [t['rep'] for t in rows]==list(range(1,reps+1))
        rates=[t['tps'] for t in rows]
        result.append(dict(model=warm['model'],mode=mode,
            **{'tps_'+str(i+1):v for i,v in enumerate(rates)},
            median_tps=median(rates),delta_pct=100*(median(rates)/control-1),
            pooled_tps=steps*lanes*reps/sum(t['decode_s'] for t in rows),
            p95_ms=med(mode,'p95_ms'),prefill_s=med(mode,'prefill_s'),
            pairs=med(mode,'pairs'),avx2_rows=med(mode,'avx2_rows'),ggml_rows=med(mode,'ggml_rows'),
            faults=med(mode,'faults'),masked=sum(t['masked'] for t in rows),
            checked_ids=reps*(steps+1)*lanes))
    save(tag,result)
    print('peak WS GiB',max(r['peak_ws'] for r in trials)/2**30)
    print('all IDs match',len(trials)*lanes*(steps+1))

def bench_experts(tag):
    rows=read(tag)
    assert len(rows)==256 and all(r['bitwise'] and r['experts']==64 for r in rows)
    result=[]
    for n in (1,2):
        by=defaultdict(list)
        for r in rows:
            if r['rows']==n and r['rep']:by[r['variant']].append(r['us_per_eval'])
        assert len(by)==16
        for name,values in by.items():
            assert len(values)==7
            result.append(dict(rows=n,mode=name,us=median(values),
                throughput_delta_pct=100*(median(by['base'])/median(values)-1),
                fastest_us=min(values),slowest_us=max(values)))
    save(tag,sorted(result,key=lambda x:(x['rows'],x['us'])))
for tag in sys.argv[1:] or ['bonsai','qwen','individual','sostenida','experts']:
    if Path(tag).name=='experts':bench_experts(tag)
    else:panel(tag)
