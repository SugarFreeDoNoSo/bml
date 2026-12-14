#pragma once
#include "l1_dot.hpp"

namespace bmlx::l1 {
struct Policy {
    unsigned bytes=0;
    Dot kernel=nullptr;
    bool pair=false;
    std::string name="ggml";
};

inline Policy configure(const char *kib,const char *mode,const char *pair) {
    if (!kib) {
        check(!mode && !pair,"L1 kernel requires tile size");
        return {};
    }
    unsigned size=0;
    for (unsigned n:{4,8,12,16,24,32,48}) if (std::to_string(n)==kib) size=n;
    check(size && (!pair || !strcmp(pair,"0") || !strcmp(pair,"1")),"L1 parameters");
    const std::string name=mode?mode:"ggml";
    return {size*1024,select_dot(name),!pair || pair[0]=='1',name};
}

inline const Policy &current() {
    static const Policy p=configure(getenv("BMLX_L1_KIB"),getenv("BMLX_L1_DOT"),getenv("BMLX_L1_PAIR"));
    return p;
}

struct alignas(64) Stats {
    uint64_t evaluations=0, paired=0, simd_rows=0, ggml_rows=0;
};
inline std::array<Stats,nodes> stats{};
inline void report(const Policy &p) {
    Stats all;
    for (const auto &s:stats) {
        all.evaluations+=s.evaluations;
        all.paired+=s.paired;
        all.simd_rows+=s.simd_rows;
        all.ggml_rows+=s.ggml_rows;
    }
    check(all.evaluations && (!p.kernel || all.simd_rows),"no compatible L1 products");
    printf("TILES bytes=%u dot=%s pairing=%d evaluations=%llu pairs=%llu simd_rows=%llu ggml_rows=%llu\n",
           p.bytes,p.name.c_str(),int(p.pair),(unsigned long long)all.evaluations,
           (unsigned long long)all.paired,(unsigned long long)all.simd_rows,
           (unsigned long long)all.ggml_rows);
}

inline unsigned tile_rows(size_t bytes,size_t stride) {
    check(stride && stride<=bytes,"L1 budget below one row");
    return unsigned(bytes/stride);
}

inline void project(const Policy &p,const Matrix &m,unsigned cols,Prepared *inputs,
                    const float **x,float **out,unsigned count,Stats &s) {
    const auto *type=ggml_get_type_traits_cpu(m.type);
    const auto stride=ggml_row_size(m.type,cols);
    const unsigned block=tile_rows(p.bytes,stride);
    const auto *data=m.mapped?m.mapped:m.data.data();
    check(type && type->vec_dot && data && (m.mapped || m.data.size()==stride*m.rows),"L1 matrix");
    for (unsigned i=0;i<count;++i) inputs[i].ensure(type->vec_dot_type,cols,x[i]);
    const bool simd=p.kernel && m.type==GGML_TYPE_Q4_K;
    if (simd) check(type->vec_dot_type==GGML_TYPE_Q8_K && cols%256==0 &&
                    stride==cols/256*144 && ggml_row_size(GGML_TYPE_Q8_K,cols)==cols/256*292,
                    "L1 Q4_K ABI");
    (simd?s.simd_rows:s.ggml_rows)+=uint64_t(count)*m.rows;
    // Only whole rows. Revisit the same weight interval before advancing.
    for (unsigned r=0;r<m.rows;r+=block) {
        const unsigned end=std::min(m.rows,r+block);
        for (unsigned i=0;i<count;++i) {
            const auto *q=inputs[i].bytes;
            if (simd) {
                for (unsigned j=r;j<end;++j) out[i][j]=p.kernel(data+j*stride,q,cols);
            } else {
                for (unsigned j=r;j<end;++j) type->vec_dot(cols,out[i]+j,0,data+j*stride,0,q,0,1);
            }
        }
    }
}

inline void evaluate_rows(const Policy &p,const Expert &e,const float **x,float **y,
                          unsigned count,Stats &s) {
    check(count>=1 && count<=2,"L1 group size");
    for (unsigned k=0;k<3;++k) check(e[k].rows==nrows(k),"L1 dimensions");
    Prepared scratch[2];
    alignas(64) float gate[2][hidden],up[2][hidden],act[2][hidden];
    float *g[]={gate[0],gate[1]},*u[]={up[0],up[1]};
    const float *a[]={act[0],act[1]};
    project(p,e[Gate],width,scratch,x,g,count,s);
    project(p,e[Up],width,scratch,x,u,count,s);
    for (unsigned i=0;i<count;++i) ggml_vec_swiglu_f32(hidden,act[i],gate[i],up[i]);
    project(p,e[Down],hidden,scratch,a,y,count,s);
    for (unsigned i=0;i<count;++i)
        for (unsigned r=0;r<width;++r) check(std::isfinite(y[i][r]),"L1 non-finite result");
    s.evaluations+=count;
    s.paired+=count==2;
}

// Pair only adjacent requests in this graph invocation. The slot indices
// remain those of the original router even when its top-k order differs.
template<class Emit>
inline unsigned schedule(const int32_t *first,const int32_t *second,bool pair,
                         unsigned ith,unsigned nth,Emit emit) {
    unsigned used=0,done=0;
    for (unsigned i=0;i<top;++i) {
        int other=-1;
        if (second && pair) {
            for (unsigned j=0;j<top;++j) if (!(used&(1u<<j)) && first[i]==second[j]) {
                used|=1u<<j;
                other=top+j;
                break;
            }
        }
        if (i%nth==ith) {
            emit(first[i],i,other);
            done+=other<0?1:2;
        }
    }
    if (second) for (unsigned j=0;j<top;++j) if (!(used&(1u<<j)) && (top+j)%nth==ith) {
        emit(second[j],top+j,-1);
        ++done;
    }
    return done;
}
} // namespace bmlx::l1
