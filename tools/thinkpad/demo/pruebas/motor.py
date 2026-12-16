"""End-to-end smoke and token accounting on the actual local model. No network."""
import subprocess,json
from pathlib import Path
base=Path(__file__).resolve().parents[2]
engine=base/'demo/MotorBMLX.exe'
# Use an empty model path without modifying the real files.
missing=subprocess.run([engine],cwd=engine.parent,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,timeout=10)
diagnostic=json.loads(missing.stdout)
assert missing.returncode==1 and diagnostic['event']=='error' and 'Qwen4-' in diagnostic['message']
print('OK aviso de pesos ausentes',flush=True)
proc=subprocess.Popen([engine],cwd=base,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
results=[]
def read():
    ln=proc.stdout.readline()
    if not ln:raise RuntimeError(('unexpected EOF',proc.poll()))
    return json.loads(ln)
def request(data,expect_error=False):
    proc.stdin.write((json.dumps(data,ensure_ascii=True)+'\n').encode('ascii'));proc.stdin.flush()
    answer='';prefills=[];tokens=0
    while True:
        e=read()
        if e['event']=='prefill': prefills.append(e)
        if e['event']=='loaded':
            assert e['expertBytes']==18119393280 and e['kib']==32 and e['kernel']=='avx2'
        if e['event']=='error':
            print(e,flush=True)
            if not expect_error:raise RuntimeError(e)
            return None
        if e['event']=='token':
            tokens+=1
            assert e['generated']==tokens and e['avxRows']==e['experts']*3072 and e['avxRows']>0
            answer+=e['text']
        if e['event']=='done':
            answer+=e.pop('text')
            assert e['generated']==tokens and 0<tokens<=data['max'] and not expect_error
            assert prefills and prefills[-1]['processed']==e['input']
            assert e['avxRows']==e['experts']*3072 and e['experts']>0
            assert 0<=e['pairs']*2<=e['experts'] and e['limit']<=7680*1024*1024
            assert e['input']+e['generated']<=2048
            assert 0<e['first']<=e['elapsed'] and e['rate']>=0
            e.update(answer=answer,reused=prefills[0]['reused'],omitted=prefills[0]['omitted'])
            print(json.dumps(e,ensure_ascii=False),flush=True)
            results.append(e)
            return e
try:
    banner=read();print(banner,flush=True)
    assert banner['event']=='ready' and banner['kernel']=='avx2' and banner['kib']==32
    history=[]
    def ask(text,n=48):
        history.append(dict(role='user',text=text))
        a=request(dict(op='generate',messages=history,max=n))
        history.append(dict(role='assistant',text=a['answer']))
        return a
    a=ask('¿Cuál es la capital de Chile? Responde con una sola palabra.')
    assert 'santiago' in a['answer'].casefold()
    b=ask('¿En qué continente se encuentra esa ciudad? Una sola frase.')
    assert 'améric' in b['answer'].casefold() or 'americ' in b['answer'].casefold() or 'sur' in b['answer'].casefold()
    assert b['reused']>0
    history=[]
    c=ask('Escribe los números del uno al veinte, separados por comas.',6)
    assert c['generated']==6 and c['reason']=='limit' and c['reused']==0
    request(dict(op='generate',messages=[{'role':'user','text':' hola'*2600}],max=128),True)
    request(dict(op='generate',messages=[{'role':'user','text':'Hola'}],max=513),True)
    history=[]
    d=ask('Responde únicamente con el resultado de 27 + 15.',12)
    assert '42' in d['answer']
    # A full old exchange cannot fit. Drop it as a unit and reuse only
    # an exact retained prefix. This test needs no extra-long inference.
    history=[dict(role='user',text=' hola'*2500),dict(role='assistant',text='Hola')]
    z=ask('Responde únicamente con el resultado de 9 × 9.',512)
    assert z['omitted']==1 and z['reused']==0 and '81' in z['answer']
    request(dict(op='generate',messages=[{'role':'assistant','text':'Hola'}],max=32),True)
    proc.stdin.write(b'{"op":"exit"}\n');proc.stdin.flush()
    assert proc.wait(timeout=12)==0
    print('OK',flush=True)
finally:
    if proc.poll() is None:
        proc.kill();proc.wait()
    (base/'demo/pruebas/motor.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
