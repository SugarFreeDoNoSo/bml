#pragma once
// Only the test worker uses this. It denies that process access to every
// complete virtual page inside a routed GGUF weight tensor. No disk writes.
static void isolate_gguf_experts(const llama_model *model){
    SYSTEM_INFO sys{};GetSystemInfo(&sys);
    const uintptr_t page=sys.dwPageSize;
    check(page && !(page&(page-1)),"page size");
    uint64_t bytes=0,guarded=0;
    unsigned tensors=0;
    auto protect=[&](const ggml_tensor *t){
        check(t && t->data && t->type==GGML_TYPE_Q4_K && ggml_is_contiguous(t),"routed tensor");
        const uintptr_t start=reinterpret_cast<uintptr_t>(t->data);
        const auto size=ggml_nbytes(t);
        const uintptr_t lo=(start+page-1)&~(page-1);
        const uintptr_t hi=(start+size)&~(page-1);
        DWORD previous=0;
        check(hi>lo && VirtualProtect(reinterpret_cast<void*>(lo),hi-lo,PAGE_NOACCESS,&previous),
              "No se pudieron aislar las páginas GGUF de expertos.");
        MEMORY_BASIC_INFORMATION region{};
        check(VirtualQuery(reinterpret_cast<void*>(lo),&region,sizeof region)==sizeof region &&
              region.Protect==PAGE_NOACCESS && region.Type==MEM_MAPPED &&
              reinterpret_cast<uintptr_t>(region.BaseAddress)+region.RegionSize>=hi,
              "No se pudo verificar la protección de las páginas GGUF.");
        bytes+=size;
        guarded+=hi-lo;
        ++tensors;
    };
    for(int l=0;l<layers;++l){
        const auto &layer=model->layers.at(l);
        if(layer.ffn_gate_up_exps)protect(layer.ffn_gate_up_exps);
        else {protect(layer.ffn_gate_exps);protect(layer.ffn_up_exps);}
        protect(layer.ffn_down_exps);
    }
    check(bytes==ssd::payload && guarded+tensors*2*page>=bytes,"incomplete GGUF coverage");
    std::fprintf(stderr,"GGUF_GUARD tensors=%u total=%llu protected=%llu page=%llu\n",
         tensors,(unsigned long long)bytes,(unsigned long long)guarded,(unsigned long long)page);
    std::fflush(stderr);
}
