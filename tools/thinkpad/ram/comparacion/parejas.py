"""Paired fully resident CPU comparison. Never load two workers together."""
from pathlib import Path
from datetime import datetime,timezone
import sys,time,json,statistics,os,hashlib
from collections import defaultdict
here=Path(__file__).resolve().parent
dest=Path(os.environ.get('BMLX_LOG_DIR',here)).resolve()
dest.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(here.parent/'pruebas'))
from medir import Motor,prompt
messages=[dict(role='user',text=prompt)]
def reference(model):
    q=here.parent/'pruebas'/('medidas-'+model+'.jsonl')
    fmt='ggml' if model=='27B' else 'avx2'
    all_ids=[json.loads(x) for x in q.read_text('utf8').splitlines()]
    ids=[x['ids'] for x in all_ids if x['kernel']==fmt and x['rep']]
    assert len(set(tuple(x) for x in ids))==1 and len(ids[0])==48
    return fmt,ids[0]
def trial(model,family,repeats=2):
    fmt,ids=reference(model)
    assert family in ('aplicacion','operador','igual')
    # Two fresh processes per implementation, order ABBA for the app. For
    # operator-only tests, alternate graphs in the same raw, native process.
    plans=[('llama',['stock']*repeats),('demo',[fmt]*repeats),('demo',[fmt]*repeats),('llama',['stock']*repeats)]
    if family in ('operador','igual'):
        exe='nativo' if family=='operador' else 'demo'
        plans=[(exe,['stock',fmt,fmt,'stock']),(exe,[fmt,'stock','stock',fmt])]
    out=dest/(family+'-'+model+'.jsonl')
    print('INICIO',family,model,datetime.now().isoformat(timespec='seconds'),flush=True)
    totals=defaultdict(list)
    inputs=None
    ranks=defaultdict(int)
    with out.open('w',encoding='utf8') as fh:
        for block,(exe,profiles) in enumerate(plans):
            path=here/(exe+'.exe')
            exe_hash=hashlib.sha256(path.read_bytes()).hexdigest()
            worker=Motor(path)
            try:
                # Warmup is genuine greedy inference, not part of timed results.
                # Each measured query starts over with an empty context.
                for n,profile in enumerate([profiles[0]]+profiles):
                    length=48 if n or block<2 else 8
                    start=time.perf_counter()
                    v=worker.run(model,messages,length,profile,None if n==0 else ids)
                    v['wall_ms']=round(1000*(time.perf_counter()-start))
                    if inputs is None:inputs=v['inputIds']
                    assert inputs==v['inputIds'] and v['reused']==0 and v['newInput']==len(inputs)
                    assert v['build']=={'llama':'llama.cpp-native','demo':'demo','nativo':'native-raw'}[exe]
                    if profile=='stock':assert v['rows']==v['avxRows']==v['ggmlRows']==v['projections']==0
                    if n:
                        assert v['teacherForced'] and v['ids']==ids and v['generated']==len(ids)
                        assert len(v['predicted'])==len(ids) and len(v['stepUs'])==len(ids)-1
                        assert abs(sum(v['stepUs'])/1e6-(len(ids)-1)/v['rate'])<0.0001
                        assert v['readOps']==0 and v['readBytes']==0
                    else:
                        assert not v['teacherForced'] and v['ids']==v['predicted'][:len(v['ids'])]
                    key=v['build']+'/'+profile
                    if n:ranks[key]+=1;totals[key].append(v)
                    v.update(block=block+1,rep=ranks[key] if n else 0,variant=key,family=family,
                             prompt=prompt,executable=exe_hash,utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
                    print(json.dumps(v,ensure_ascii=False),file=fh,flush=True)
                    print(model,key,'turno' if n else 'carga',v['rep'],round(v['rate'],2),'t/s',v['first'],'ms',
                        v['totalMs'],'ms',v['buffers'],'lecturas',v['readBytes'],flush=True)
            finally:worker.close()
    for key,seq in totals.items():
        print('MEDIANA',model,key,len(seq),round(statistics.median(x['rate'] for x in seq),3),
              round(statistics.median(x['first'] for x in seq)),round(statistics.median(x['totalMs'] for x in seq)),flush=True)
    print('FIN',family,model,flush=True)
if __name__=='__main__':
    for item in sys.argv[1:] or ['aplicacion:4B','aplicacion:9B','operador:4B','operador:9B','aplicacion:27B','igual:4B','igual:9B','igual:27B']:
        family,model=item.split(':');trial(model,family)
    print('OK',flush=True)
