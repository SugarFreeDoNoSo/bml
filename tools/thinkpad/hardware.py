"""Inspect Windows logical cores and L1 topology, using Windows x64 API layouts."""
import ctypes as c,struct,json
k=c.windll.kernel32
def query(fn,*args):
    need=c.c_ulong()
    fn(*args,None,0,c.byref(need),None,0)
    buf=c.create_string_buffer(need.value)
    if not fn(*args,buf,need,c.byref(need),None,0):raise c.WinError()
    return buf.raw
data=query(k.GetSystemCpuSetInformation)
i=0
cores={}
while i<len(data):
    size,typ,idx,group,logical,core,lastcache,node,efficiency,flags=struct.unpack_from('<IIIH6B',data,i)
    if typ==0 and group==0:
        cores[logical]=dict(index=core,efficiency_class=efficiency)
    i+=size
fn=k.GetLogicalProcessorInformationEx
need=c.c_ulong()
fn(2,None,c.byref(need))
buf=c.create_string_buffer(need.value)
if not fn(2,buf,c.byref(need)):raise c.WinError()
i=0
while i<need.value:
    typ,size,level,assoc,line,nbytes,kind=struct.unpack_from('<IIBBHII',buf,i)
    mask,=struct.unpack_from('<Q',buf,i+40)
    if typ==2 and kind==2 and level==1:
        for logical,info in cores.items():
            if mask&(1<<logical):info.update(L1D_bytes=nbytes,ways=assoc,line_bytes=line)
    i+=size
print(json.dumps(cores,indent=2))
