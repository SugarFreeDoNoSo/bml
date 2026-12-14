#pragma once
#include "fused_dot.hpp"
#include <algorithm>

namespace bmlx::fused {
constexpr unsigned window=8;
struct Policy {
    unsigned cap=0;
    bool serial=false;
};

inline Policy configure(const char *size,const char *serial) {
    if (!size) {
        check(!serial,"missing fusion width");
        return {};
    }
    check(!serial || !strcmp(serial,"1"),"invalid fusion control");
    check(!strcmp(size,"2") || !strcmp(size,"4") || !strcmp(size,"8"),"fusion width");
    check(serial || l1::supported_isa(false),"fusion requires AVX2/F16C/FMA");
    return {unsigned(size[0]-'0'),serial!=nullptr};
}

inline const Policy &current() {
    static const auto p=configure(getenv("BMLX_FUSE"),getenv("BMLX_FUSE_SERIAL"));
    return p;
}

struct Group {
    int expert;
    unsigned n;
    unsigned char slot[window];
};

// GGML invokes all threads for each node. Independent, deterministic plans
// need neither shared work queues nor locks. Ties go to the first lightest thread.
template<class Emit>
inline unsigned schedule(const void *ids,size_t stride,unsigned rows,unsigned cap,
                         unsigned ith,unsigned nth,Emit emit) {
    check(rows && rows<=window && nth && nth<=nodes && ith<nth &&
          (cap==2 || cap==4 || cap==8),"fusion schedule");
    Group groups[window*top];
    unsigned char index[experts]{};
    unsigned total=0,largest=0;
    for (unsigned r=0;r<rows;r++) {
        const auto *route=static_cast<const unsigned char *>(ids)+r*stride;
        for (unsigned s=0;s<top;s++) {
            int32_t e;
            memcpy(&e,route+s*sizeof(e),sizeof(e));
            check(e>=0 && e<experts,"fusion route");
            if (!index[e] || groups[index[e]-1].n==cap) {
                groups[total].expert=e;
                groups[total].n=0;
                index[e]=static_cast<unsigned char>(++total);
            }
            auto &g=groups[index[e]-1];
            g.slot[g.n++]=static_cast<unsigned char>(r*top+s);
            largest=std::max(largest,g.n);
        }
    }
    unsigned load[nodes]{};
    for (unsigned n=largest;n>0;n--) for (unsigned k=0;k<total;k++) {
        const auto &g=groups[k];
        if (g.n!=n) continue;
        const unsigned owner=unsigned(std::min_element(load,load+nth)-load);
        load[owner]+=n;
        if (owner==ith) emit(g);
    }
    return load[ith];
}

struct alignas(64) Stats {
    uint64_t groups[window+1]{};
    uint64_t fused=0, passes=0;
};
inline std::array<Stats,nodes> stats{};
inline std::array<Stats,nodes> prefill{};
inline void begin_decode() {
    prefill=stats;
    stats={};
}

inline void report(const char *phase,const std::array<Stats,nodes> &counts) {
    Stats all;
    uint64_t total=0;
    printf("FUSION phase=%s cap=%u serial=%d work=",phase,current().cap,int(current().serial));
    for (const auto &s:counts) {
        uint64_t work=0;
        for (unsigned i=1;i<=window;i++) {
            all.groups[i]+=s.groups[i];
            work+=i*s.groups[i];
        }
        total+=work;
        all.fused+=s.fused;
        all.passes+=s.passes;
        printf("%llu,",(unsigned long long)work);
    }
    printf(" evaluations=%llu fused=%llu passes=%llu groups=",
           (unsigned long long)total,(unsigned long long)all.fused,(unsigned long long)all.passes);
    for (unsigned i=1;i<=window;i++) printf("%llu,",(unsigned long long)all.groups[i]);
    puts("");
}

inline bool compatible(const Expert &e) {
    for (unsigned k=0;k<3;k++) {
        const auto &m=e[k];
        if (m.type!=GGML_TYPE_Q4_K) return false;
        const auto cols=ncols(k);
        const auto bytes=cols/256*144;
        check(m.rows==nrows(k) && ggml_row_size(m.type,cols)==bytes &&
              (m.mapped || m.data.size()==bytes*m.rows) &&
              ggml_get_type_traits_cpu(m.type)->vec_dot_type==GGML_TYPE_Q8_K &&
              ggml_row_size(GGML_TYPE_Q8_K,cols)==cols/256*292,"fusion layout");
    }
    return true;
}

// The scratch arrays live in the multi-input path only. Gate and Up reuse
// the same quantized input. Down always quantizes the new activation.
inline void shared(const Expert &e,const float **x,float **y,unsigned n) {
    auto run=kernel(n);
    Prepared q[window];
    alignas(64) float gate[window][hidden],up[window][hidden],act[window][hidden];
    float *g[window],*u[window];
    for (unsigned i=0;i<n;i++) {
        q[i].ensure(GGML_TYPE_Q8_K,width,x[i]);
        g[i]=gate[i];
        u[i]=up[i];
    }
    run(e[Gate],width,q,g);
    run(e[Up],width,q,u);
    static_assert(width!=hidden,"Down must invalidate Prepared");
    for (unsigned i=0;i<n;i++) {
        ggml_vec_swiglu_f32(hidden,act[i],gate[i],up[i]);
        q[i].ensure(GGML_TYPE_Q8_K,hidden,act[i]);
    }
    run(e[Down],hidden,q,y);
    for (unsigned i=0;i<n;i++) for (unsigned j=0;j<width;j++)
        check(std::isfinite(y[i][j]),"non-finite fused result");
}

inline void evaluate(const Policy &p,const Expert &e,const float **x,float **y,unsigned n,Stats &s) {
    check(n && n<=p.cap && n<=window,"fusion count");
    ++s.groups[n];
    if (n>1 && !p.serial && compatible(e)) {
        shared(e,x,y,n);
        s.fused+=n;
        s.passes++;
    } else {
        for (unsigned i=0;i<n;i++) evaluate_mode(e,x[i],y[i],true);
        s.passes+=n;
    }
}

inline unsigned dispatch(const Policy &p,const Expert *bank,const ggml_tensor *ids,
                         const ggml_tensor *x,float *output,unsigned ith,unsigned nth) {
    unsigned done=0;
    for (int64_t row=0;row<x->ne[2];row+=window) {
        const auto *routes=static_cast<const unsigned char *>(ids->data)+row*ids->nb[1];
        const auto rows=unsigned(std::min<int64_t>(window,x->ne[2]-row));
        done+=schedule(routes,ids->nb[1],rows,p.cap,ith,nth,[&](const Group &g) {
            const float *in[window];
            float *out[window];
            for (unsigned i=0;i<g.n;i++) {
                auto offset=(row+g.slot[i]/top)*x->nb[2];
                in[i]=reinterpret_cast<const float *>(static_cast<const unsigned char *>(x->data)+offset);
                out[i]=output+(row*top+g.slot[i])*width;
            }
            evaluate(p,bank[g.expert],in,out,g.n,stats[ith]);
        });
    }
    return done;
}
} // namespace bmlx::fused
