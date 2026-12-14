#pragma once
#include "check.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace bmlx {
using Maximum=int (*)(const float*,int);
inline int portable_max(const float *p,int n) {
    int best=0;
    for (int i=0;i<n;i++) {
        check(std::isfinite(p[i]),"nonfinite logit");
        if (p[i]>p[best]) best=i;
    }
    return best;
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2"),noinline))
inline int avx2_max(const float *p,int n) {
    auto maxv=_mm256_set1_ps(-std::numeric_limits<float>::max());
    auto limit=_mm256_set1_ps(std::numeric_limits<float>::max());
    auto sign=_mm256_set1_ps(-0.0f);
    int i=0;
    for (;i+8<=n;i+=8) {
        auto v=_mm256_loadu_ps(p+i);
        check(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign,v),limit,_CMP_LE_OQ))==255,
              "nonfinite logit");
        maxv=_mm256_max_ps(maxv,v);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes,maxv);
    float best=*std::max_element(lanes,lanes+8);
    for (;i<n;++i) {
        check(std::isfinite(p[i]),"nonfinite logit");
        best=std::max(best,p[i]);
    }
    return int(std::find(p,p+n,best)-p);
}
__attribute__((target("avx512f"),noinline))
inline int avx512_max(const float *p,int n) {
    auto maxv=_mm512_set1_ps(-std::numeric_limits<float>::max());
    auto limit=_mm512_set1_ps(std::numeric_limits<float>::max());
    int i=0;
    for (;i+16<=n;i+=16) {
        auto v=_mm512_loadu_ps(p+i);
        check(_mm512_cmp_ps_mask(_mm512_abs_ps(v),limit,_CMP_LE_OQ)==65535,"nonfinite logit");
        maxv=_mm512_mask_max_ps(maxv,0xffff,maxv,v);
    }
    float lanes[16];
    _mm512_storeu_ps(lanes,maxv);
    float best=*std::max_element(lanes,lanes+16);
    for (;i<n;++i) {
        check(std::isfinite(p[i]),"nonfinite logit");
        best=std::max(best,p[i]);
    }
    return int(std::find(p,p+n,best)-p);
}
#endif
struct Kernel { Maximum maximum; const char *name; };
inline Kernel kernel(const std::string &mode,bool avx2,bool avx512) {
#if defined(__x86_64__) && defined(__GNUC__)
    if ((mode=="auto" || mode=="avx512") && avx512) return {avx512_max,"avx512"};
    if ((mode=="auto" || mode=="avx2") && avx2) return {avx2_max,"avx2"};
#else
    (void)avx2;
    (void)avx512;
#endif
    check(mode=="auto" || mode=="portable","unavailable selection kernel");
    return {portable_max,"portable"};
}
inline Kernel choose(const std::string &mode) {
#if defined(__x86_64__) && defined(__GNUC__)
    return kernel(mode,__builtin_cpu_supports("avx2"),__builtin_cpu_supports("avx512f"));
#else
    return kernel(mode,false,false);
#endif
}
inline Kernel selector() {
    static const auto k=choose(std::getenv("BMLX_SELECT")?std::getenv("BMLX_SELECT"):"portable");
    return k;
}
}
