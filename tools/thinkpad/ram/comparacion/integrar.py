"""Export only verified local timings (no user messages) to the embedded view."""
from pathlib import Path
import json,hashlib,math,statistics
root=Path(__file__).resolve().parent
def read(p):return json.loads((root/p).read_text('utf8'))
data=read('resumen.json')
snapshot={}
dates=set()
for record in data['comparaciones']:
    f=root/record['archivo']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==record['sha256_log']
    dates.update(json.loads(x)['utc'][:10] for x in f.read_text('utf8').splitlines())
    family=record['familia'];model=record['modelo']
    values=[v for v in data['medianas'] if v['familia']==family and v['modelo']==model]
    assert [v['motor'] for v in values]==['BMLX','llama.cpp']
    assert all(v['medidas']==4 and v['salida']==48 for v in values)
    snapshot.setdefault(family,{})[model]=[[v[k] for k in ['tokens_s','primero_s','total_s']] for v in values]
for model in ['4B','9B']:
    summary=read('tarjetas-'+model+'.json')[-1]
    turns=[json.loads(x) for x in (root/('tarjetas-'+model+'.jsonl')).read_text('utf8').splitlines()]
    dates.update(x['utc'][:10] for x in turns)
    assert summary['tarjeta']=='Conjunto'
    pair=[]
    for name,kernel in [('BMLX','avx2'),('llama','stock')]:
        v=summary[name]
        rows=[x for x in turns if x['rep'] and x['kernel']==kernel]
        assert len(rows)==v['turnos']==6
        assert round(1e6*sum(x['decodeSteps'] for x in rows)/sum(sum(x['stepUs']) for x in rows),4)==v['tokens_s']
        assert statistics.median(x['first'] for x in rows)/1000==v['primero_s']
        assert abs(sum(x['totalMs'] for x in rows)/6000-v['tiempo_medio_s'])<1e-5
        pair.append([v['tokens_s'],v['primero_s'],round(v['tiempo_medio_s'],5)])
    snapshot.setdefault('tarjetas',{})[model]=pair
assert dates=={'2026-12-16'},'Confirma la fecha indicada en la interfaz antes de actualizar las cifras históricas.'
assert {k:len(v) for k,v in snapshot.items()}=={'igual':3,'aplicacion':3,'operador':2,'tarjetas':2,'ssd':1}
assert all(math.isfinite(n) and n>0 for family in snapshot.values() for pair in family.values() for entry in pair for n in entry)
serialized=json.dumps(snapshot,ensure_ascii=True,indent=2)
assert '<' not in serialized and '>' not in serialized
(root.parent/'src'/'mediciones.json').write_text(serialized+'\n','utf8')
print('OK',sum(map(len,snapshot.values())),'comparaciones verificadas para la interfaz')
