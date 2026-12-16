#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <gguf.h>
#include "llama-model.h"
#include "dense_l1.hpp"
#include <nlohmann/json.hpp>
#include <map>
#include <memory>
#include <string>
#include <filesystem>

using dense::check;
using dense::now;
using Json=nlohmann::json;
namespace fs=std::filesystem;
static constexpr uint64_t MiB=1024ULL*1024;
struct Config {
    std::string id,name;
    uint64_t fileBytes;
    bool ternary;
};
static Config select_config(const std::string &id) {
    if(id=="4B")return {id,"Qwen3.5-4B-Q4_K_S.gguf",2590430368,false};
    if(id=="9B")return {id,"Qwen3.5-9B-Q4_K_S.gguf",5394097376,false};
    if(id=="27B")return {id,"Ternary-Bonsai-2.5-27B-Q2_0.gguf",7673194848,true};
    throw std::runtime_error("No se reconoce ese modelo.");
}

static uint64_t physical_free() {
    MEMORYSTATUSEX m{};m.dwLength=sizeof(m);
    check(GlobalMemoryStatusEx(&m),"No se pudo consultar la RAM.");
    return m.ullAvailPhys;
}
static PROCESS_MEMORY_COUNTERS memory_status() {
    PROCESS_MEMORY_COUNTERS pm{};
    check(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)),"No se pudo consultar la memoria del motor.");
    return pm;
}
static uint64_t working_set() {return memory_status().WorkingSetSize;}
static IO_COUNTERS io_status(){
    IO_COUNTERS c{};
    check(GetProcessIoCounters(GetCurrentProcess(),&c),"No se pudo consultar la E/S.");
    return c;
}
static uint64_t tune_worker(const Config &cfg) {
    check(dense::l1::supported_isa(false),"Se requieren AVX2, FMA y F16C.");
    check(SetProcessAffinityMask(GetCurrentProcess(),15),"No se pudieron asignar los cuatro núcleos de rendimiento.");
    const uint64_t target=cfg.fileBytes+2048*MiB;
    uint64_t free=physical_free();
    for(int i=0;i<25 && free<target;++i){Sleep(100);free=physical_free();}
    if(free<target)throw std::runtime_error("La versión "+cfg.id+" requiere al menos "+
        std::to_string((target+MiB-1)/MiB)+" MiB de RAM disponibles. Cierra otras aplicaciones o elige un modelo más pequeño.");
    // Local, temporary limits on this worker. No system settings are changed.
    const uint64_t budget=cfg.fileBytes+1280*MiB;
    check(SetProcessWorkingSetSizeEx(GetCurrentProcess(),cfg.fileBytes+96*MiB,budget,
        QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE),
        "Windows no pudo reservar memoria física para los pesos.");
    return budget;
}

// Enumerate the whole GGUF catalogue and the runtime tensors, including tied
// weights. Lock the disjoint union of address ranges instead of double counting
// any shared page. All weights must be in ordinary private, committed CPU RAM.
struct Resident {
    using Span=std::pair<uintptr_t,uintptr_t>;
    std::vector<Span> spans;
    uint64_t page=0,bytes=0,nt=0,locked=0,pages=0,sweeps=0;
    bool pinned=false;
    Resident()=default;
    Resident(const Resident&)=delete;
    ~Resident(){unlock();}
    void unlock(){
        for(auto [a,b]:spans)VirtualUnlock(reinterpret_cast<void*>(a),b-a);
        spans.clear();pinned=false;
    }
    void take(const llama_model *m,const std::string &filename){
        check(!pinned && spans.empty() && m && m->arch==LLM_ARCH_QWEN35,"Se requiere un modelo denso Qwen3.5 compatible.");
        SYSTEM_INFO si{};GetSystemInfo(&si);page=si.dwPageSize;
        check(page==4096,"Tamaño de página inesperado.");
        std::vector<Span> raw;
        gguf_init_params params{};params.no_alloc=true;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(gguf_init_from_file(filename.c_str(),params),gguf_free);
        check(bool(meta),"No se pudo leer el catálogo GGUF.");
        nt=gguf_get_n_tensors(meta.get());
        for(uint64_t i=0;i<nt;++i){
            const auto name=gguf_get_tensor_name(meta.get(),i);
            auto t=m->get_tensor(name);
            if(!t || !t->data || ggml_nbytes(t)!=gguf_get_tensor_size(meta.get(),i)
                || t->type!=gguf_get_tensor_type(meta.get(),i))
                throw std::runtime_error(std::string("Tensor GGUF sin cargar o modificado: ")+name);
            bytes+=ggml_nbytes(t);
        }
        check(nt>0 && bytes==llama_model_size(m),"El inventario de pesos no coincide con el modelo.");
        for(auto &kv:m->tensors_by_name){
            const auto *t=kv.second;
            check(t && t->data && ggml_nbytes(t),"Tensor sin datos en la RAM.");
            uintptr_t ptr=reinterpret_cast<uintptr_t>(t->data);
            raw.emplace_back(ptr/page*page,((ptr+ggml_nbytes(t)+page-1)/page)*page);
        }
        std::sort(raw.begin(),raw.end());
        std::vector<Span> merged;
        for(auto [a,b]:raw){
            if(!merged.empty() && merged.back().second>=a)merged.back().second=std::max(b,merged.back().second);
            else merged.emplace_back(a,b);
        }
        for(auto [a,b]:merged){
            while(a<b){
                MEMORY_BASIC_INFORMATION v{};
                check(VirtualQuery(reinterpret_cast<void*>(a),&v,sizeof v)==sizeof v &&
                      v.State==MEM_COMMIT && v.Type==MEM_PRIVATE,"Se detectaron pesos fuera de la RAM privada.");
                uintptr_t next=std::min(b,reinterpret_cast<uintptr_t>(v.BaseAddress)+v.RegionSize);
                check(next>a,"Rango de direcciones inválido.");
                while(a<next){
                    auto end=std::min<uintptr_t>(next,a+128*MiB);
                    if(!VirtualLock(reinterpret_cast<void*>(a),end-a)){
                        const auto err=GetLastError();
                        throw std::runtime_error("Windows no pudo fijar todos los pesos en RAM (código "+
                            std::to_string(err)+"). Libera memoria e inténtalo de nuevo.");
                    }
                    spans.emplace_back(a,end);
                    pages+=(end-a)/page;
                    a=end;
                }
            }
        }
        check(pages>0 && pages*page>=bytes,"Faltan páginas de pesos en la RAM.");
        pinned=true;
        audit();
    }
    void audit(){
        check(pinned,"Falta la reserva física del modelo.");
        std::vector<PSAPI_WORKING_SET_EX_INFORMATION> vec(16384);
        locked=0;
        uint64_t valid=0;
        size_t n=0;
        auto query=[&](){
            check(QueryWorkingSetEx(GetCurrentProcess(),vec.data(),DWORD(n*sizeof(vec[0]))),
                  "Windows no pudo verificar las páginas de pesos.");
            for(size_t i=0;i<n;i++){
                const auto state=vec[i].VirtualAttributes;
                valid+=state.Valid;
                locked+=(state.Valid && state.Locked);
            }
            n=0;
        };
        for(auto [a,b]:spans)for(uintptr_t v=a;v<b;v+=page){
            vec[n].VirtualAddress=reinterpret_cast<void*>(v);vec[n].VirtualAttributes.Flags=0;
            if(++n==vec.size())query();
        }
        if(n)query();
        if(valid!=pages || locked!=pages)
            throw std::runtime_error("Residencia incompleta. Páginas activas "+std::to_string(valid)+
                ", fijadas "+std::to_string(locked)+", esperadas "+std::to_string(pages)+".");
        ++sweeps;
    }
    Json proof()const{
        return {{"fileTensors",nt},{"weightBytes",bytes},{"pages",pages},{"pinnedPages",locked},
                {"pageBytes",page},{"audits",sweeps},{"mmap",false},{"lazy",false}};
    }
};
