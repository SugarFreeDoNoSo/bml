"""Validate the whole measurement trail before computing any paired ratios."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import csv,hashlib,json,os,sys
here=Path(__file__).resolve().parent
dest=Path(os.environ.get('BMLX_LOG_DIR',here)).resolve()
gib=2**30
def fp(tokens):
    return hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode('ascii')).hexdigest()
def paired(f):
    events=[json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip()]
    q4=f.stem=='qwen4-mmap'
    name,model=('ssd','35B-A3B') if q4 else f.stem.split('-')
    assert name in ('ssd','igual','operador','aplicacion')
    rows=[e for e in events if e['rep']>0]
    assert len(events)==(12 if name=='aplicacion' else 10) and len(rows)==8,(f,len(events),len(rows))
    assert all(e['event']=='done' and e['reused']==0 and e['teacherForced']==bool(e['rep']) for e in events)
    assert len({tuple(e['inputIds']) for e in events})==len({e['prompt'] for e in events})==1
    same=rows[0]['ids']
    assert len(same)==48 and all(e['ids']==same and e['generated']==len(e['predicted'])==48 for e in rows)
    if q4:assert same==events[0]['ids']
    else:
        assert len(rows[0]['inputIds'])==54
        ref=here.parent/'pruebas'/('medidas-'+model+'.jsonl')
        assert any(d['kernel']==('ggml' if model=='27B' else 'avx2') and d['ids']==same
                   for d in map(json.loads,ref.read_text('utf-8').splitlines()) if d['rep'])
    out=defaultdict(list)
    if name in ('igual','operador'):
        assert len({e['executable'] for e in events})==1
        assert len({e['pages'] for e in events})==1
        assert [e['kernel']=='stock' for e in rows]==[True,False,False,True,False,True,True,False]
    elif name=='aplicacion':
        assert len({e['executable'] for e in events})==2
        assert [e['kernel']=='stock' for e in rows]==[True,True,False,False,False,False,True,True]
    for e in events:
        assert e['rate']>0 and 0<e['first']<=e['elapsed']
        ref=e['variant']=='stock' if q4 else e['kernel']=='stock'
        key='llama.cpp' if ref else 'BMLX'
        if q4:
            assert e['mmap'] and e['limit']<=7.5*gib and (e['avxRows']==0)==ref
            assert e['avxRows']==3072*e['experts']
        else:
            assert e['family']==name and e['model']==model and not e['mmap'] and not e['lazy']
            assert e['fileTensors']=={'4B':426,'9B':427,'27B':851}[model]
            assert e['pages']==e['pinnedPages']>0 and e['pages']*e['pageBytes']>=e['weightBytes']
            assert e['ram']>=e['weightBytes'] and e['readOps']==e['readBytes']==0 and e['audits']>=4
            assert e['buffers'].get('CPU_REPACK',0)==(168 if name=='aplicacion' and ref and model!='27B' else 0)
            if ref:assert e['rows']==e['avxRows']==e['ggmlRows']==e['projections']==0
            else:
                assert e['kib']==32 and e['rows']==e['avxRows']+e['ggmlRows']>0
                assert (e['avxRows']==0)==(model=='27B')
            if e['rep']:
                assert e['decodeSteps']==len(e['stepUs'])==47
                assert abs(sum(e['stepUs'])*1e-6-47/e['rate'])<0.0001
        if e['rep']:out[key].append(e)
    results=[]
    for key in ['BMLX','llama.cpp']:
        group=out[key]
        assert sorted(e['rep'] for e in group)==[1,2,3,4]
        mid=lambda col:median(e[col] for e in group)
        diffs=[sum(x!=y for x,y in zip(e['predicted'],e['ids'])) for e in group]
        obj=dict(familia=name,modelo=model,motor=key,medidas=len(group),entrada=len(rows[0]['inputIds']),salida=48,
            tokens_s=mid('rate'),minimo=min(e['rate'] for e in group),maximo=max(e['rate'] for e in group),
            conjunto_s=len(group)/sum(1/e['rate'] for e in group),
            primero_s=mid('first')/1000,total_s=mid('elapsed' if q4 else 'totalMs')/1000,
            proceso_GiB=mid('ram')/gib,predicciones_diferentes=max(diffs),
            paginas=None,pesos_GiB=None,lecturas_B=None,minimo_libre_GiB=None,mediana_paso_ms=None,
            p95_paso_ms=None,preparacion_s=None,control='mmap' if q4 else 'RAM')
        if not q4:
            steps=sorted(t for e in group for t in e['stepUs'])
            obj.update(paginas=mid('pages'),pesos_GiB=mid('weightBytes')/gib,
                lecturas_B=sum(e['readBytes'] for e in group),minimo_libre_GiB=min(e['minFree'] for e in group)/gib,
                mediana_paso_ms=median(steps)/1000,p95_paso_ms=steps[(len(steps)*95+99)//100-1]/1000,
                preparacion_s=mid('prefillMs')/1000)
        results.append(obj)
    a,b=results
    comp=dict(familia=name,modelo=model,delta_tps_pct=100*(a['tokens_s']/b['tokens_s']-1),
              delta_conjunto_pct=100*(a['conjunto_s']/b['conjunto_s']-1),
              primero_BMLX_menos_llama_ms=1000*(a['primero_s']-b['primero_s']),
              total_BMLX_menos_llama_ms=1000*(a['total_s']-b['total_s']),
              sha256_entrada=fp(rows[0]['inputIds']),sha256_respuesta=fp(same),archivo=f.name,
              sha256_log=hashlib.sha256(f.read_bytes()).hexdigest())
    if name!='aplicacion':
        pairs=list(zip(out['BMLX'],out['llama.cpp']))
        comp.update(pares_mayor_tasa_BMLX=sum(x['rate']>y['rate'] for x,y in pairs),
                    pares_menor_tiempo_BMLX=sum(x['elapsed']<y['elapsed'] for x,y in pairs))
    print(f"{name:10} {model:8}  B / L    t/s {a['tokens_s']:6.3f} / {b['tokens_s']:6.3f} ({comp['delta_tps_pct']:+.1f}%)    primero {a['primero_s']:.3f} / {b['primero_s']:.3f}    total {a['total_s']:.3f} / {b['total_s']:.3f}    delta conjunto {comp['delta_conjunto_pct']:+.1f}%")
    return results,comp
def main():
    files=sys.argv[1:] or [x+'-'+m+'.jsonl' for x,models in
             [('igual',['4B','9B','27B']),('operador',['4B','9B']),('aplicacion',['4B','9B','27B'])] for m in models]+['qwen4-mmap.jsonl']
    stats=[];deltas=[];hashes={}
    for file in files:
        rows,delta=paired(dest/file)
        sig=(delta['sha256_entrada'],delta['sha256_respuesta'])
        assert hashes.setdefault(delta['modelo'],sig)==sig
        stats.extend(rows);deltas.append(delta)
    if sys.argv[1:]:return
    def simplify(row):
        return {k:round(v,5) if type(v)==float else v for k,v in row.items()}
    data={'medianas':list(map(simplify,stats)),'comparaciones':list(map(simplify,deltas))}
    (dest/'resumen.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n','utf8')
    for name,table in data.items():
        with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as csvfile:
            w=csv.DictWriter(csvfile,fieldnames=list(table[0]),delimiter=';')
            w.writeheader()
            for row in table:w.writerow({k:str(v).replace('.',',') if type(v)==float else v for k,v in row.items()})
    print('OK',len(files),'series',sum(x['medidas'] for x in stats),'turnos, mismos tokens por modelo.')
if __name__=='__main__':main()
