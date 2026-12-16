#pragma once
#include "residente.hpp"

// The hook in llama/src/llama-graph.cpp, produced by ../port.py, preserves
// activation functions, Hadamard input (Bonsai), normalization and attention.
// This binary has no Qwen4 MoE path and uses real BMLX dense projections.
bool bmlx_enabled(){return false;}
ggml_tensor *bmlx_dispatch(ggml_context*,ggml_tensor*,ggml_tensor*,int) {
    throw std::runtime_error("Se esperaba un modelo denso.");
}
static dense::l1::Policy policy;
static std::string mode="avx2";
static bool useQ2=false;
struct alignas(64) Count {
    uint64_t rows=0,projections=0,pairs=0;
};
static std::array<Count,dense::nodes> counters{};
static std::vector<uint64_t> allRows,simdRows;
static uint64_t q4mats=0,ffnMats=0;
bool use_dense_bmlx(){return mode!="stock";}

static void init_dense(const llama_model *model,const Config &cfg){
    check(model->arch==LLM_ARCH_QWEN35 && model->hparams.n_layer()==(cfg.ternary?64u:32u),"Arquitectura densa inesperada.");
    useQ2=cfg.ternary;
    if(mode=="avx2")check(!useQ2,"El kernel AVX2 de BMLX requiere Q4_K.");
    check(mode=="base" || mode=="stock" || mode=="avx2" || mode=="ggml","Perfil desconocido.");
    policy=(mode=="avx2" || mode=="ggml")?
        dense::l1::configure("32",mode.c_str(),"1"):dense::l1::Policy{};
    if(mode=="avx2")check(policy.kernel && policy.pair && policy.bytes==32768,"Falta el perfil L1 AVX2.");
    allRows.clear();simdRows.clear();q4mats=ffnMats=0;
    for(uint32_t i=0;i<model->hparams.n_layer();++i){
        const auto &l=model->layers.at(i);
        uint64_t all=0,simd=0;
        for(const auto *t:{l.ffn_gate,l.ffn_up,l.ffn_down}){
            check(t && t->data && t->ne[2]==1 && t->ne[3]==1 && ggml_is_contiguous(t),"Matriz densa no válida.");
            check(useQ2?t->type==GGML_TYPE_Q2_0:(t->type==GGML_TYPE_Q4_K || t->type==GGML_TYPE_Q5_K),"Tipo de matriz inesperado.");
            auto *traits=ggml_get_type_traits_cpu(t->type);
            check(traits && traits->vec_dot && ggml_row_size(traits->vec_dot_type,t->ne[0])<=sizeof(dense::Prepared::bytes),
                "Fila de activación demasiado grande.");
            all+=t->ne[1];++ffnMats;
            if(t->type==GGML_TYPE_Q4_K){simd+=t->ne[1];++q4mats;}
        }
        allRows.push_back(all);simdRows.push_back(simd);
    }
    check(q4mats==(useQ2?0u:92u),"Cobertura de matrices Q4_K distinta de la prevista.");
}
static void compute_ffn(ggml_tensor *dst,int ith,int nth,void*) {
    auto *w=dst->src[0], *x=dst->src[1];
    check(nth>=1 && nth<=dense::nodes && ith>=0 && ith<nth && w->data && ggml_is_contiguous(w)
        && x->type==GGML_TYPE_F32 && x->nb[0]==4 && x->ne[0]==w->ne[0] &&
        x->ne[2]==1 && x->ne[3]==1 && ggml_is_contiguous(dst),"Dimensiones de proyección inesperadas.");
    const int cols=w->ne[0],rows=w->ne[1];
    const int lo=rows*ith/nth,hi=rows*(ith+1)/nth;
    dense::Matrix m;
    m.type=w->type;m.rows=hi-lo;
    m.mapped=static_cast<const unsigned char*>(w->data)+lo*w->nb[1];
    const int span=policy.pair?2:1;
    auto &c=counters[ith];
    for(int r=0;r<x->ne[1];r+=span){
        const int count=std::min<int>(span,x->ne[1]-r);
        const float *in[2];float *out[2];
        for(int j=0;j<count;j++){
            in[j]=reinterpret_cast<const float*>(static_cast<const unsigned char*>(x->data)+(r+j)*x->nb[1]);
            out[j]=static_cast<float*>(dst->data)+(r+j)*rows+lo;
        }
        if(policy.bytes){
            dense::Prepared inputs[2];
            dense::l1::project(policy,m,cols,inputs,in,out,count,dense::l1::stats[ith]);
        }else m.multiply(cols,in[0],out[0]);
        c.rows+=count*m.rows;
        if(!ith){c.projections+=count;c.pairs+=(count==2);}
    }
}
ggml_tensor *dense_project(ggml_context *ctx,ggml_tensor *w,ggml_tensor *x){
    check((useQ2?w->type==GGML_TYPE_Q2_0:(w->type==GGML_TYPE_Q4_K || w->type==GGML_TYPE_Q5_K))
        && w->ne[2]==1 && w->ne[3]==1,"Se esperaba una matriz densa.");
    ggml_tensor *args[]={w,x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],1,1,args,2,compute_ffn,GGML_N_TASKS_MAX,nullptr);
}
static void reset_counts(){ counters={};dense::l1::stats={}; }
struct Coverage {uint64_t rows=0,simd=0,ggml=0,projections=0,pairs=0;};
static Coverage verify_path(int processed,int logs) {
    Coverage c;
    for(int t=0;t<dense::nodes;++t){
        const auto &s=dense::l1::stats[t];const auto &d=counters[t];
        c.rows+=d.rows;c.projections+=d.projections;c.pairs+=d.pairs;
        c.simd+=s.simd_rows;c.ggml+=s.ggml_rows;
    }
    if(!use_dense_bmlx()){check(!c.rows,"El control stock activó BMLX.");return c;}
    // Only final logits are requested per chunk, so the last FFN may
    // run on the retained input positions only (depends on backend).
    int last=processed;
    if(c.projections==3*(uint64_t(processed)*(allRows.size()-1)+logs))last=logs;
    check(c.projections==3*(uint64_t(processed)*(allRows.size()-1)+last),"Faltan proyecciones.");
    uint64_t expected=0,simd=0;
    for(size_t i=0;i<allRows.size();i++){
        const int repeat=(i+1==allRows.size())?last:processed;
        expected+=repeat*allRows[i];simd+=repeat*simdRows[i];
    }
    check(c.rows==expected && expected>0 && (!policy.bytes || c.simd+c.ggml==expected),"Filas densas incompletas.");
    if(mode=="avx2")check(c.simd==simd && simd>0 && policy.bytes==32768 && policy.kernel,
          "Faltan filas en el kernel AVX2 de 32 KiB.");
    return c;
}
