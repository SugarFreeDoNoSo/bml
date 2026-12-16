"""Identify tensor layouts, metadata, and the source chat template. No model code."""
from pathlib import Path
import struct,collections,re,sys
def inspect(path,verbose=False):
    with path.open('rb') as f:
        read=f.read
        def one(fmt):return struct.unpack('<'+fmt,read(struct.calcsize('<'+fmt)))[0]
        def string():return read(one('Q')).decode('utf8',errors='replace')
        def value(t,skip=False):
            if t==8:
                if not skip: return string()
                f.seek(one('Q'),1)
            elif t==9:
                inner,n=one('I'),one('Q')
                for _ in range(n):value(inner,True)
                return n
            else:return one('BbHhIif?xxQqd'[t])
        assert read(4)==b'GGUF' and one('I')==3
        nt,nk=one('Q'),one('Q')
        meta={}
        for _ in range(nk):
            key=string()
            meta[key]=value(one('I'))
        tensors=[]
        for _ in range(nt):
            name=string()
            shape=tuple(one('Q') for _ in range(one('I')))
            dtype,offset=one('I'),one('Q')
            tensors.append((name,shape,dtype,offset))
        print(path.name,nt,'tensors',meta.get('general.architecture'),meta.get("tokenizer.ggml.tokens"))
        ff=[t for t in tensors if re.match(r'blk\.\d+\.ffn_(up|down|gate)\.weight$',t[0])]
        print(collections.Counter((s,t) for name,s,t,_ in ff))
        print('weights by type',collections.Counter(t for name,s,t,_ in tensors))
        template=meta.get('tokenizer.chat_template','')
        print('system', [l.strip()[:120] for l in template.splitlines() if "im_start|>system" in l][:3])
        print('effort',template[-390:])
        if verbose:print(*[x for x in tensors if x[0].startswith('blk.0.')],sep='\n')
        return tensors
if __name__=='__main__':
    for pat in (sys.argv[1:] or ['Qwen3.5*.gguf','Ternary*.gguf']):
        for path in Path('model').glob(pat): inspect(path)
