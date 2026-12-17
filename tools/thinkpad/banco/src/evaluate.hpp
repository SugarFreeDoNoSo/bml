#pragma once
#include "reader.hpp"
#include "l1.hpp"

namespace ssd {
struct alignas(64) Visits { uint64_t records=0, tiles=0; };
inline std::array<Visits,nodes> visits{};
inline std::unique_ptr<Reader> reader;

// Consume the stored offsets directly. Each pair of consecutive input rows
// reuses the same weight tile if both rows were routed to this expert.
inline void evaluate_tiles(Reader &r,const l1::Policy &p,unsigned key,const float **x,
                           float **y,unsigned count,l1::Stats &s,Visits &v){
    const auto *block=r.get(key);
    if(!block){
        for(unsigned i=0;i<count;++i)std::fill_n(y[i],width,0.0f);
        return; // main thread rejects this forward pass before using its logits
    }
    Prepared scratch[2];
    alignas(64) float gate[2][hidden],up[2][hidden],act[2][hidden];
    for(unsigned i=0;i<count;++i)scratch[i].ensure(GGML_TYPE_Q8_K,width,x[i]);
    const auto &schedule=r.plan.schedule;
    const auto project=[&](const Fragment &f,unsigned i,float *dst,int cols){
        const Byte *w=block+f.data;
        for(unsigned j=0;j<f.rows;++j,w+=f.stride)
            dst[f.row+j]=p.kernel(w,scratch[i].bytes,cols);
    };
    unsigned j=0;
    for(;j<2*pairs;j+=2){
        for(unsigned i=0;i<count;++i){
            project(schedule[j],i,gate[i],width);
            project(schedule[j+1],i,up[i],width);
        }
        v.records+=2;
        ++v.tiles;
    }
    for(unsigned i=0;i<count;++i){
        ggml_vec_swiglu_f32(hidden,act[i],gate[i],up[i]);
        scratch[i].ensure(GGML_TYPE_Q8_K,hidden,act[i]);
    }
    for(;j<records;++j){
        for(unsigned i=0;i<count;++i)project(schedule[j],i,y[i],hidden);
        ++v.records;
        ++v.tiles;
    }
    for(unsigned i=0;i<count;++i)
        for(int k=0;k<width;++k)
            if(!std::isfinite(y[i][k]))r.bad.store(true,std::memory_order_release);
    s.evaluations+=count;
    s.paired+=count==2;
    s.simd_rows+=uint64_t(count)*(width+2*hidden);
}
inline void evaluate_stored(const l1::Policy &p,int key,const float **x,float **y,
                            unsigned count,int ith){
    evaluate_tiles(*reader,p,key,x,y,count,l1::stats[ith],visits[ith]);
}
inline void healthy(){
    check(reader && !reader->bad.load(std::memory_order_acquire),
          "Un experto BMLX no pasó la comprobación. Verifica los archivos del banco.");
}
inline void verify_coverage(int ith,const l1::Stats &s){
    const uint64_t groups=s.evaluations-s.paired;
    check(visits[ith].tiles==groups*tiles && visits[ith].records==groups*records,
          "No se recorrieron todos los fragmentos BMLX.");
}
inline Doc status(){
    uint64_t n=0,m=0;
    for(const auto &v:visits){n+=v.tiles;m+=v.records;}
    return {{"manifest",reader->identity},{"openMs",reader->open_ms},
            {"bytes",uint64_t(bundle_count)*bundle_bytes},{"files",bundle_count},
            {"experts",total},{"tiles",tiles*total},{"records",records*total},
            {"seen",reader->seen.load()},{"tileVisits",n},{"recordVisits",m}};
}
} // namespace ssd
