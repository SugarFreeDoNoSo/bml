"""Validate the raw observations; keep per-profile and per-turn results separate."""
from pathlib import Path
from statistics import median
from collections import defaultdict
import csv, json
here=Path(__file__).resolve().parent
def summarize(model):
    raw=[json.loads(x) for x in (here/('medidas-'+model+'.jsonl')).read_text('utf8').splitlines()]
    assert len(raw)==(4 if model=='27B' else 17)
    assert raw[0]['rep']==0
    data=raw[1:]
    expect=(['ggml'] if model=='27B' else ['stock','base','ggml','avx2'])
    control='ggml' if model=='27B' else 'base'
    ref=next(d['ids'] for d in data if d['kernel']==control)
    assert len({d['prompt'] for d in data})==1 and len({d['input'] for d in data})==1
    pages=raw[0]['pages']
    for d in raw:
        assert d['pinnedPages']==d['pages']==pages>0 and d['pages']*d['pageBytes']>=d['weightBytes']
        assert d['readBytes']==d['readOps']==d['reused']==0 and not d['mmap'] and not d['lazy']
        assert d['ram']>=d['weightBytes'] and d['fileTensors']>0
        if d['rep']:
            assert len(d['ids'])==d['generated']==48 and d['decodeSteps']==47
            assert abs(47*1000/d['rate']-d['decodeMs'])<0.51
            if d['kernel']!='stock':assert d['ids']==ref
        if d['kernel']=='avx2':
            assert d['kib']==32 and d['avxRows']>d['ggmlRows']>0
            assert d['avxRows']+d['ggmlRows']==d['rows']
        if d['kernel']=='ggml':
            assert d['kib']==32 and d['avxRows']==0 and d['ggmlRows']==d['rows']>0
    def gib(x):return round(x/2**30,3)
    def seconds(x):return round(x/1000,3)
    for k in expect:
        r=[d for d in data if d['kernel']==k]
        assert len(r)==(3 if model=='27B' else 4)
        assert len(set(tuple(d['ids']) for d in r))==1
        e=r[0]
        idx=next((i+1 for i,(a,b) in enumerate(zip(ref,e['ids'])) if a!=b),None)
        yield dict(model=model,profile=k,runs=len(r),input=e['input'],output=e['generated'],
            coldLoad_s=seconds(raw[0]['loadMs']) if k==('ggml' if model=='27B' else 'avx2') else None,
            tps=round(median(d['rate'] for d in r),3),minimum=round(min(d['rate'] for d in r),3),
            maximum=round(max(d['rate'] for d in r),3),pooled=round(len(r)/sum(1/d['rate'] for d in r),3),
            first_s=seconds(median(d['first'] for d in r)),total_s=seconds(median(d['totalMs'] for d in r)),
            tensors=e['fileTensors'],pinned=pages,totalPages=e['pages'],weights_GiB=gib(e['weightBytes']),
            resident_GiB=gib(median(d['ram'] for d in r)),process_peak_GiB=gib(max(d['peakWS'] for d in r)),
            freeMin_GiB=gib(min(d['minFree'] for d in r)),readBytes=sum(d['readBytes'] for d in r),
            avxRows=e['avxRows'],ggmlRows=e['ggmlRows'],avxPercent=round(100*e['avxRows']/e['rows'],3) if e['rows'] else None,
            firstTokenDifferentFromBMLX=idx)
if __name__=='__main__':
    results=[]
    for m in ['4B','9B','27B']:results.extend(summarize(m))
    (here/'resumen.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    with (here/'resumen.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter=';')
        w.writeheader()
        for d in results:
            w.writerow({k:str(v).replace('.',',') if isinstance(v,float) else v for k,v in d.items()})
            print(*(d[key] for key in ['model','profile','tps','first_s','total_s','resident_GiB','freeMin_GiB','readBytes','avxPercent']))
    print("OK")
