"""Prepare and run an equal-layout A/B on the separate Qwen4 mmap demonstration."""
from pathlib import Path
import json,sys,statistics,os,hashlib
from datetime import datetime,timezone
here=Path(__file__).resolve().parent
base=here.parents[1]
sys.path.insert(0,str(here.parent/'pruebas'))
from medir import prompt,Motor
def replace_once(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def build_source():
    # Test-only copies. Graph selection is switched *before* creating each
    # context. Any use of the custom operator in stock mode fails verification.
    code=(base/'demo/src/engine.cpp').read_text('utf8')
    header=(base/'demo/src/bmlx_local.hpp').read_text('utf8')
    header=replace_once(header,'bool bmlx_enabled() { return true; }',
        'static bool qwen_custom=true;\nbool bmlx_enabled() { return qwen_custom; }')
    header=replace_once(header,'    check(c.n && c.rows==', '''    if(!qwen_custom){check(!c.n && !c.rows,"Control no aislado.");return c;}
    check(c.n && c.rows==''')
    code=replace_once(code,'#include "bmlx_local.hpp"',header.replace('#pragma once',''))
    code=replace_once(code,'        load();','''        qwen_custom=req.at("custom").get<bool>();
        batch.reset();ctx.reset();cached.clear();
        auto replay=req.value("replay",std::vector<int>{});
        check(replay.empty() || int(replay.size())==maximum,"Secuencia incompleta");
        std::vector<int> ids,predicted;
        load();''')
    code=replace_once(code,'        check(prompt.n==','        check(!qwen_custom || prompt.n==')
    code=replace_once(code,'            check(c.n==prompt.n+', '            check(!qwen_custom || c.n==prompt.n+')
    code=replace_once(code,'            if(llama_vocab_is_eog(vocab,id))','''            predicted.push_back(id);
            if(!replay.empty()){
                id=replay.at(i);
                check(id>=0 && id<vocabSize,"Token no válido");
            }
            if(llama_vocab_is_eog(vocab,id))''')
    code=replace_once(code,'            pending+=piece(vocab,id);','            ids.push_back(id);pending+=piece(vocab,id);')
    code=replace_once(code,'if(std::strcmp(name,"done")==0)r["reason"]=why;', '''if(std::strcmp(name,"done")==0){
                r["reason"]=why;r["variant"]=qwen_custom?"bmlx":"stock";
                r["teacherForced"]=!replay.empty();r["ids"]=ids;r["predicted"]=predicted;
                r["inputIds"]=chat.input;r["reused"]=reused;r["mmap"]=true;
            }''')
    (here/'medir-q4.cpp').write_text(code,encoding='utf8',newline='\n')
def compare():
    dest=Path(os.environ.get('BMLX_LOG_DIR',here)).resolve()
    dest.mkdir(parents=True,exist_ok=True)
    exe_hash=hashlib.sha256((here/'medir-q4.exe').read_bytes()).hexdigest()
    m=Motor(here/'medir-q4.exe')
    def query(on,seq=None):
        req=dict(op='generate',custom=on,max=48,messages=[dict(role='user',text=prompt)])
        if seq is not None:req['replay']=seq
        m.p.stdin.write((json.dumps(req)+'\n').encode());m.p.stdin.flush()
        text=''
        while True:
            e=m.event()
            if e['event']=='token':text+=e['text']
            elif e['event']=='done':
                assert e['generated']==48 and e['reused']==0
                assert (e['avxRows']>0)==on and e['avxRows']==e['experts']*3072
                if seq is not None:assert seq==e['ids']
                e['answer']=text+e.pop('text')
                return e
    try:
        with (dest/'qwen4-mmap.jsonl').open('w',encoding='utf8') as f:
            def log(d,i):
                d.update(rep=i,prompt=prompt,executable=exe_hash,utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
                print(json.dumps(d,ensure_ascii=False),file=f,flush=True)
                print(i,d['variant'],round(d['rate'],3),d['first'],d['elapsed'],round(d['ram']/2**30,2),flush=True)
            a=query(True);log(a,0)
            b=query(False);log(b,0)
            print('Primera diferencia en generación libre',next((i+1 for i,(x,y) in enumerate(zip(a['ids'],b['ids'])) if x!=y),None),flush=True)
            results=[]
            for i,order in enumerate([[False,True],[True,False],[True,False],[False,True]],1):
                for on in order:
                    d=query(on,a['ids'])
                    assert d['inputIds']==a['inputIds'] and d['teacherForced']
                    log(d,i);results.append(d)
            for k in ('bmlx','stock'):
                rows=[r for r in results if r['variant']==k]
                print(k,*(round(statistics.median(r[key] for r in rows),3) for key in ['rate','first','elapsed']),flush=True)
            print('OK',flush=True)
    finally:m.close()
if __name__=='__main__':
    if '--preparar' in sys.argv:build_source()
    else:compare()
