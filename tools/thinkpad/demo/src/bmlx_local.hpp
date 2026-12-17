#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include "llama-model.h"
#include "l1.hpp"

// port/dispatch.inc is the local part of bml/tools/qwen4/main.cpp, generated
// by ../port.py. All sites share the same real BMLX bank and L1 stats.
using namespace bmlx;
#ifdef BMLX_SSD
#include "evaluate.hpp"
#ifdef BMLX_TEST_ISOLATE
#include "aislar.hpp"
#endif
#else
static std::vector<Expert> bank;
#endif
static l1::Policy policy;
struct alignas(64) Counter { uint64_t n = 0; };
static std::array<Counter,nodes> calls{};
bool bmlx_enabled() { return true; }
#ifdef BMLX_SSD
#include "dispatch_ssd.inc"
#else
#include "dispatch.inc"
#endif

// The linked llama graph also has the earlier, optional Bonsai adapter.
// This binary accepts only Qwen4 and can never substitute the dense path.
bool use_dense_bmlx(){ return false; }
ggml_tensor *dense_project(ggml_context *,ggml_tensor *,ggml_tensor *){
    throw std::runtime_error("Se esperaba Qwen4 con expertos.");
}

static uint64_t bind_experts(const llama_model *model) {
    check(model && model->arch == LLM_ARCH_QWEN4EXP &&
          model->hparams.n_layer() == layers, "Modelo incompatible. Se requiere Qwen4-35B-A3B.");
#ifdef BMLX_SSD
    check(policy.bytes==ssd::tile && policy.kernel && policy.pair,"Se requiere BMLX L1 y AVX2.");
    try{ssd::reader=std::make_unique<ssd::Reader>();}
    catch(const ssd::Doc::exception&){throw std::runtime_error("Metadatos del banco BMLX dañados.");}
#ifdef BMLX_TEST_ISOLATE
    isolate_gguf_experts(model);
#endif
    return ssd::payload;
#else
    bank.resize(layers*experts);
    uint64_t bytes=0;
    for (int l=0; l<layers; ++l) {
        const auto &layer=model->layers.at(l);
        auto *both=layer.ffn_gate_up_exps;
        const ggml_tensor *w[]={both?both:layer.ffn_gate_exps,both?both:layer.ffn_up_exps,layer.ffn_down_exps};
        for (unsigned k=0;k<3;++k) {
            auto *t=w[k];
            const int factor=both && k!=Down?2:1;
            check(t && t->data && ggml_is_contiguous(t) && t->type==GGML_TYPE_Q4_K &&
                  t->ne[0]==ncols(k) && t->ne[1]==factor*nrows(k) &&
                  t->ne[2]==experts && t->ne[3]==1, "La geometría Q4_K de los expertos no coincide.");
            const size_t size=ggml_row_size(t->type,ncols(k))*nrows(k);
            check(size*experts*factor==ggml_nbytes(t),"Tamaño de matriz inválido.");
            for (int e=0;e<experts;++e) {
                auto &m=bank[l*experts+e][k];
                m.type=t->type; m.rows=nrows(k);
                m.mapped=static_cast<const unsigned char*>(t->data)+(e*factor+(k==Up && both))*size;
                bytes+=size;
            }
        }
    }
    check(bytes==18119393280ULL,"Banco de expertos incompleto.");
    return bytes;
#endif
}

struct Coverage { uint64_t n=0, rows=0, pairs=0; };
static Coverage verify_path() {
    Coverage c;
    for (int t=0;t<nodes;++t) {
        const auto &s=l1::stats[t];
#ifdef BMLX_SSD
        ssd::verify_coverage(t,s);
#endif
        check(s.ggml_rows==0 && calls[t].n==s.evaluations,"BMLX no usó la ruta AVX2 solicitada.");
        c.n+=s.evaluations;
        c.rows+=s.simd_rows;
        c.pairs+=s.paired;
    }
    check(c.n && c.rows==c.n*(width+2*hidden) && policy.bytes==32768 && policy.kernel &&
          policy.name=="avx2", "Fallo al verificar la cobertura de BMLX L1 de 32 KiB.");
    return c;
}

static uint64_t physical_free() {
    MEMORYSTATUSEX m{};m.dwLength=sizeof(m);
    check(GlobalMemoryStatusEx(&m),"No se pudo consultar la RAM.");
    return m.ullAvailPhys;
}
static uint64_t working_set() {
    PROCESS_MEMORY_COUNTERS pm{};
    check(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)),"No se pudo consultar el proceso.");
    return pm.WorkingSetSize;
}
static uint64_t tune_worker() {
    check(l1::supported_isa(false),"Este equipo requiere AVX2, F16C y FMA.");
    policy=l1::configure("32","avx2","1");
    check(policy.kernel && policy.bytes==32768 && policy.pair,"No se pudo activar BMLX L1 de 32 KiB.");
    check(SetProcessAffinityMask(GetCurrentProcess(),15),"No se pudieron asignar los cuatro núcleos de rendimiento.");
    // Limit only this child. Mapped pages remain file-backed and evictable.
    constexpr uint64_t MiB=1ULL<<20;
    uint64_t free=physical_free();
    // A just-closed worker may leave a few dirty / file-backed pages
    // on the way back to Windows' available pool. Keep the safety floor.
    for(int i=0;i<30 && free<3072*MiB;++i) {
        Sleep(100);
        free=physical_free();
    }
    check(free>=3072*MiB,"Hay menos de 3 GiB disponibles. Libera memoria e inténtalo de nuevo.");
    const uint64_t budget=std::min<uint64_t>(7680*MiB,free-1536*MiB);
    check(SetProcessWorkingSetSizeEx(GetCurrentProcess(),4*MiB,budget,
          QUOTA_LIMITS_HARDWS_MAX_ENABLE | QUOTA_LIMITS_HARDWS_MIN_DISABLE),
          "Windows no pudo fijar el límite de RAM del motor.");
    return budget;
}
