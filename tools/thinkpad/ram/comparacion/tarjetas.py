"""Matched FFN benchmark on the three actual one-click prompts in the app."""
import json,sys,re,os,hashlib,html,statistics
from datetime import datetime,timezone
from pathlib import Path
here=Path(__file__).resolve().parent
dest=Path(os.environ.get("BMLX_LOG_DIR",here)).resolve()
sys.path.insert(0,str(here.parent/'pruebas'))
from medir import Motor
prompts=[html.unescape(s) for s in re.findall('data-prompt="([^"]+)"',(here.parent/'src/ui.html').read_text('utf8'))]
assert len(prompts)==3
labels=['Caché L1','Python','Valparaíso']
def test(model):
    dest.mkdir(parents=True,exist_ok=True)
    exe=here/'demo.exe'
    sha=hashlib.sha256(exe.read_bytes()).hexdigest()
    worker=Motor(exe)
    try:
        with (dest/('tarjetas-'+model+'.jsonl')).open('w',encoding='utf8') as f:
            def run(i,k,rep,ids=None):
                d=worker.run(model,[dict(role='user',text=prompts[i])],128 if ids is None else len(ids),k,ids)
                assert d['build']=='demo' and d['reused']==0 and d['buffers']=={'CPU':d['fileTensors']}
                assert d['teacherForced']==(ids is not None)
                if ids is not None:assert d['ids']==ids
                d.update(prompt=prompts[i],card=labels[i],rep=rep,executable=sha,
                         utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
                print(json.dumps(d,ensure_ascii=False),file=f,flush=True)
                print(model,d['card'],k,rep,d['input'],d['generated'],round(d['rate'],2),d['first'],d['totalMs'],flush=True)
                return d
            refs=[]
            for i in range(3):
                d=run(i,'stock' if i==1 else 'avx2',0)
                assert 2<=d['generated']<=128
                refs.append(d)
            for rep,order in enumerate(((0,1,2),(2,1,0)),1):
                for i in order:
                    profiles=['stock','avx2'] if (rep+i)%2 else ['avx2','stock']
                    for k in profiles:
                        d=run(i,k,rep,refs[i]['ids'])
                        assert d['inputIds']==refs[i]['inputIds']
    finally:worker.close()
def summary(model):
    path=dest/('tarjetas-'+model+'.jsonl')
    seq=[json.loads(x) for x in path.read_text('utf8').splitlines()]
    assert len(seq)==15 and len({x['executable'] for x in seq})==1
    for d in seq:
        assert d['model']==model and d['reused']==0 and d['readBytes']==d['readOps']==0
        assert d['pages']==d['pinnedPages']>0 and not d['mmap'] and not d['lazy']
        assert d['teacherForced']==(d['rep']!=0) and d['generated']==len(d['ids'])==len(d['stepUs'])+1
        # A free answer may evaluate one extra EOS step with no emitted token.
        # The inter-token clock covers only intervals between visible tokens.
        assert d['generated']>1 and abs(sum(d['stepUs'])/1e6-len(d['stepUs'])/d['rate'])<.0001
        if d['rep']:assert d['decodeSteps']==len(d['stepUs'])
        assert d['kernel'] in ('stock','avx2') and (d['avxRows']>0)==(d['kernel']=='avx2')
    for i,card in enumerate(labels):
        items=[x for x in seq if x['card']==card]
        assert len(items)==5 and items[0]['rep']==0
        assert all(x['prompt']==prompts[i] and x['ids']==items[0]['ids'] and x['inputIds']==items[0]['inputIds'] for x in items)
        assert [x['kernel'] for x in items[1:]]==(['stock','avx2','avx2','stock'] if i!=1 else ['avx2','stock','stock','avx2'])
    results=[]
    for card in labels+['Conjunto']:
        items=[x for x in seq if x['rep'] and (x['card']==card or card=='Conjunto')]
        def profile(k):
            v=[x for x in items if x['kernel']==k]
            n=sum(x['decodeSteps'] for x in v)
            secs=sum(sum(x['stepUs']) for x in v)/1e6
            return dict(turnos=len(v),tokens=sum(x['generated'] for x in v),pasos=n,
                tokens_s=round(n/secs,4),primero_s=statistics.median(x['first'] for x in v)/1000,
                total_s=sum(x['totalMs'] for x in v)/1000,tiempo_medio_s=sum(x['totalMs'] for x in v)/1000/len(v),
                proceso_GiB=round(statistics.median(x['ram'] for x in v)/2**30,3))
        b=profile('avx2');l=profile('stock')
        assert b['tokens']==l['tokens'] and b['pasos']==l['pasos']
        wins={'primero':0,'generacion':0,'total':0}
        for i in range(0,len(items),2):
            a,r=sorted(items[i:i+2],key=lambda d:d['kernel'])
            assert a['kernel']=='avx2' and r['kernel']=='stock' and a['ids']==r['ids'] and a['rep']==r['rep']
            wins['primero']+=a['first']<r['first']
            wins['generacion']+=a['rate']>r['rate']
            wins['total']+=a['totalMs']<r['totalMs']
        delta=round(100*(b['tokens_s']/l['tokens_s']-1),2)
        results.append(dict(modelo=model,tarjeta=card,BMLX=b,llama=l,delta_tps_pct=delta,pares_favorables_BMLX=wins))
        print(model,card,b['tokens'],b['tokens_s'],l['tokens_s'],delta,b['total_s'],l['total_s'],wins,flush=True)
    (dest/('tarjetas-'+model+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n','utf8')
if __name__=='__main__':
    for model in [s for s in sys.argv[1:] if s!='--resumir'] or ['4B','9B']:
        if '--resumir' not in sys.argv:test(model)
        summary(model)
    print('OK')
