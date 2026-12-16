"""Download immutable model revisions into the local workspace. Resume by validated ranges."""
import concurrent.futures as cf, hashlib, pathlib, subprocess, sys, time

root = pathlib.Path('model')
root.mkdir(exist_ok=True)
bonsai = 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/28a7093cc25bc151cc2b284c5570f12ce343fdcf/'
qwen = 'ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06/'
def fetch(repo, name, start, end, dest):
    temp = dest.with_suffix(dest.suffix+'.partial')
    for retry in range(5):
        r=subprocess.run(['curl.exe','-fsSL','--connect-timeout','15','--speed-limit','8000','--speed-time','35',
              '--range',f'{start}-{end-1}','--max-filesize',str(end-start),'-w','%{http_code}',
              '-o',str(temp),f'https://huggingface.co/{repo}{name}'], stdout=subprocess.PIPE)
        if r.returncode==0 and r.stdout==b'206' and temp.stat().st_size==end-start:
            temp.replace(dest)
            return dest
        time.sleep(2**retry)
    raise RuntimeError((name,start,end))

def download(repo, name, size, sha, workers=6):
    dest=root/name
    if dest.exists():
        with dest.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha: raise ValueError('Bad SHA256')
        return
    part=root/(name+'.part')
    chunk=64*1024*1024
    pos=(part.stat().st_size//chunk)*chunk if part.exists() else 0
    offset=pos
    start=time.perf_counter()
    with cf.ThreadPoolExecutor(workers) as pool, part.open('r+b' if part.exists() else 'wb') as out:
        out.seek(pos)
        def job(i): return fetch(repo,name,i,min(size,i+chunk),root/(name+f'.{i}'))
        it=iter(range(pos,size,chunk))
        pending=[pool.submit(job,next(it)) for _ in range(min(workers+1,len(range(pos,size,chunk))))]
        while pending:
            file=pending.pop(0).result()
            out.write(file.read_bytes())
            file.unlink()
            i=next(it,None)
            if i is not None: pending.append(pool.submit(job,i))
            print(name,out.tell(),size,round((out.tell()-offset)/1e6/(time.perf_counter()-start),2),'MB/s',flush=True)
    with part.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha: raise ValueError('Bad SHA256')
    part.replace(dest)
    print('verified',dest,sha,flush=True)
if __name__=='__main__':
    download(bonsai, 'Ternary-Bonsai-2.5-27B-Q2_0.gguf',7673194848,
             '84496171ca79d4d33fb45612a2afd8303ec494baf916281023b7dc9cb3b3b9fa')
