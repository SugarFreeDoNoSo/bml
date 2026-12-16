"""Same Spanish chat and same context. Check all tensor pages before and after generation."""
from pathlib import Path
import json,subprocess,sys,time,statistics,os
here=Path(__file__).resolve().parent
base=here.parents[1]
prompt="Escribe una lista numerada de 60 animales distintos, uno por línea."
def emit(o):
    return (json.dumps(o,ensure_ascii=False)+'\n').encode('utf8')
class Motor:
    def __init__(self,binary):
        self.p=subprocess.Popen([binary],cwd=base,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        assert self.event()['event']=='ready'
    def event(self):
        line=self.p.stdout.readline()
        if not line:raise RuntimeError(('fin del proceso',self.p.poll()))
        d=json.loads(line)
        if d['event']=='error':raise RuntimeError(d)
        return d
    def run(self,model,history,maximum=48,profile=None,replay=None):
        req={'op':'generate','messages':history,'model':model,'max':maximum}
        if profile:req['profile']=profile
        if replay is not None:req['replay']=replay
        self.p.stdin.write(emit(req));self.p.stdin.flush()
        answer='';tokens=0;load=0
        while True:
            d=self.event()
            if d['event']=='loaded':
                assert d['model']==model and d['pages']==d['pinnedPages']>0 and not d['mmap'] and not d['lazy']
                load=d['loadMs']
            if d['event']=='token':
                tokens+=1
                assert tokens==d['generated']
                answer+=d['text']
            if d['event']=='done':
                assert d['model']==model and d['generated']==tokens and d['pages']==d['pinnedPages']>0
                assert d['readOps']==0 and d['readBytes']==0 and not d['mmap'] and not d['lazy']
                assert d['audits']>=4 and d['fileTensors']=={'4B':426,'9B':427,'27B':851}[model]
                assert d['ram']>=d['weightBytes'] and d['minFree']>768*1024**2
                d['answer']=answer+d.pop('text')
                d['loadMs']=load
                if profile:assert d['kernel']==profile
                if d['kernel']=='avx2':
                    assert d['avxRows']>0 and d['avxRows']+d['ggmlRows']==d['rows'] and d['kib']==32
                if d['kernel']=='ggml':
                    assert d['avxRows']==0 and d['ggmlRows']==d['rows'] and d['kib']==32
                return d
    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write(emit({'op':'exit'}));self.p.stdin.flush()
                self.p.wait(timeout=10)
            finally:
                if self.p.poll() is None:self.p.kill();self.p.wait()
        assert self.p.returncode==0
def bench(model):
    orders=[['stock','base','avx2','ggml'],['base','ggml','stock','avx2'],
            ['ggml','avx2','base','stock'],['avx2','stock','ggml','base']]
    if model=='27B':orders=[['ggml'] for _ in range(3)]
    target='ggml' if model=='27B' else 'avx2'
    m=Motor(here/'medir.exe')
    ids={};out=[]
    try:
        with (here/('medidas-'+model+'.jsonl')).open('w',encoding='utf8') as report:
            for rep,order in enumerate([[target]]+orders):
                for profile in order:
                    d=m.run(model,[{'role':'user','text':prompt}],48 if rep else 8,profile)
                    assert d['generated']==(48 if rep else 8) and d['reused']==0
                    assert d['input']==d['newInput'] and len(d['ids'])==d['generated']
                    d.update(rep=rep,prompt=prompt)
                    print(json.dumps(d,ensure_ascii=False),file=report,flush=True)
                    if rep:
                        ids.setdefault(profile,set()).add(tuple(d['ids']));out.append(d)
                    print(model,rep,profile,round(d['rate'],2),'t/s',str(d['first'])+'ms',
                          round(d['ram']/2**30,3),'GiB',d['pinnedPages'],'fijadas',d['readBytes'],'bytes leídos',flush=True)
    finally:m.close()
    for profile in ids:
        rows=[d for d in out if d['kernel']==profile]
        print('MEDIANA',model,profile,round(statistics.median(d['rate'] for d in rows),3),'t/s',
            round(statistics.median(d['first'] for d in rows)/1000,2),'s',len(ids[profile]),'secuencias',flush=True)
    print('PARIDAD',model,len(set.union(*ids.values())),'secuencias',flush=True)
if __name__=='__main__':
    for model in (sys.argv[1:] or ['4B','9B','27B']):bench(model)
    print('OK',flush=True)
