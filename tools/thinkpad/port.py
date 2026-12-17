"""Produce a local-only BMLX expert adapter and hook for a dense FFN in the pinned backend."""
from pathlib import Path
import subprocess, ast
src = Path(__file__).resolve().parents[1] / 'qwen4'
if Path.cwd().resolve() != Path(__file__).resolve().parent:
    raise SystemExit("Run from tools/thinkpad.")
if subprocess.check_output(['git','-C','llama','rev-parse','HEAD'],text=True).strip() != '0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9':
    raise SystemExit("Unexpected llama.cpp version. Run preparar.ps1 first.")
out = Path('port')
out.mkdir(exist_ok=True)
def cut(s,a,b,replace=''):
    i=s.index(a)
    return s[:i]+replace+s[s.index(b,i):]
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def save(path,content):
    if not path.exists() or path.read_text(encoding='utf8')!=content:
        path.write_text(content,encoding='utf-8',newline='\n')
# Remove network-only code from the Windows test target. Keep expert math unchanged.
wire=(src/'wire.hpp').read_text(encoding='utf8')
wire=cut(wire,'#include <arpa/inet.h>','#include <array>','#include <algorithm>\n#include <cstdint>\n')
wire=cut(wire,'inline int tune','inline bool supported')
wire=cut(wire,'inline void read_packed','struct Matrix')
wire=cut(wire,'    void append','    void apply')
for name in ['check.hpp','l1_dot.hpp','l1.hpp','wire.hpp','test_l1.cpp']:
    s=wire if name=='wire.hpp' else (src/name).read_text(encoding='utf8')
    save(out/name,s)
    # Dense Q2_0 needs a Q8_0 input row of 18,496 bytes. Isolate from Qwen4 ABI.
    if name!='test_l1.cpp':
        d=s.replace('bmlx','dense').replace('bytes[width*sizeof(float)]','bytes[20480]')
        for h in ['check.hpp','l1_dot.hpp','wire.hpp']:
            d=d.replace('"'+h+'"','"dense_'+h+'"')
        save(out/('dense_'+name),d)
s=(src/'main.cpp').read_text(encoding='utf8')
s=s[s.index('static void dispatch'):s.index('struct Run {')]
s=cut(s,'    if (!remote->local','    const int layer')
s=cut(s,'    if (!ith) {','        check(nth>=1','    {\n')
s=cut(s,'        if (!ith) {','        unsigned done')
s=cut(s,'        const auto &f=fused::','        if (tiles.bytes)','        const auto &tiles=policy;\n')
s=cut(s,'    for (int64_t i=0;i<x->ne[2];)','ggml_tensor *bmlx_dispatch','}\n')
s=cut(s,'#ifdef BMLX_DAG','    ggml_tensor *args')
s=s.replace('remote->local ? GGML_N_TASKS_MAX : 1','GGML_N_TASKS_MAX')
s=s.replace('remote->bank','bank').replace('remote->calls[ith]+=done;', 'calls[ith].n+=done;')
save(out/'dispatch.inc',s)
# The persistent build shares the router, grouping and graph. It cannot
# reach the GGUF expert bank, even if the L1 policy is misconfigured.
stored=change(s,'l1::evaluate_rows(tiles,bank[layer*experts+e],','ssd::evaluate_stored(tiles,layer*experts+e,')
stored=change(stored,'other<0?1:2,l1::stats[ith]);','other<0?1:2,ith);')
stored=cut(stored,'        for (int64_t j=ith;j<count;j+=nth)','    }\n}\nggml_tensor *bmlx_dispatch',
           '        check(false,"BMLX SSD requires L1 tiles");\n')
save(out/'dispatch_ssd.inc',stored)
# The same ggml graph builder as upstream. Only intercept Qwen3.5 dense FFN when requested.
p=Path('llama/src/llama-graph.cpp')
s=subprocess.check_output(['git','-C','llama','show','HEAD:src/llama-graph.cpp']).decode()
scope={v.targets[0].id:ast.literal_eval(v.value) for v in ast.parse((src/'patch.py').read_text(encoding='utf8')).body
       if isinstance(v,ast.Assign) and v.targets[0].id in ('needle','hook')}
s=change(s,scope['needle'],scope['hook'])
a=s.index('ggml_tensor * llm_graph_context::build_ffn(')
b=s.index('ggml_tensor * llm_graph_context::build_moe_ffn(',a)
ff=s[a:b]
ff=change(ff,'    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;', '''
    extern bool use_dense_bmlx();
    extern ggml_tensor * dense_project(ggml_context *,ggml_tensor *,ggml_tensor *);
    const bool use = arch == LLM_ARCH_QWEN35 && use_dense_bmlx();
    if (use) { GGML_ASSERT(up && gate && down && !up_b && !gate_b && !down_b &&
                          type_gate == LLM_FFN_PAR && type_op == LLM_FFN_SILU); }
    auto project = [&](ggml_tensor * w,ggml_tensor * x) {
        if (!use) return build_lora_mm(w,x);
        GGML_ASSERT(!get_weight_scale(w) && !get_input_scale(w) && loras->empty());
        return dense_project(ctx0,w,build_hadamard_input(w,x));
    };
    ggml_tensor * tmp = up ? project(up, cur) : cur;''')
ff=change(ff,'build_lora_mm(gate, cur)','project(gate, cur)')
ff=change(ff,'build_lora_mm(down, cur)','project(down, cur)')
save(p,s[:a]+ff+s[b:])
# No unconditional 30+ GiB PrefetchVirtualMemory call on a 16 GB computer.
p=Path('llama/src/llama-model-loader.cpp')
s=subprocess.check_output(['git','-C','llama','show','HEAD:src/llama-model-loader.cpp']).decode()
save(p,change(s,'const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;', 'GGML_UNUSED(prefetch); const size_t prefetch_size = 0; // ThinkPad: demand paging'))
