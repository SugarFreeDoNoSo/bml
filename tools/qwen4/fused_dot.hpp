#pragma once
#include "l1_dot.hpp"

namespace bmlx::fused {
#if defined(__x86_64__) && defined(__GNUC__)
#define BMLX_FUSED_AVX2 __attribute__((target("avx2,fma,f16c")))

// Keep the same 8 product + 4 minimum lanes as the pinned GGML AVX2 path.
// A Q4_K block is read once for N independent Q8_K activation blocks.
template<unsigned N>
BMLX_FUSED_AVX2 inline void project(const Matrix &m,unsigned cols,const Prepared *q,float **out) {
    static_assert(2<=N && N<=8);
    const auto *w=m.mapped?m.mapped:m.data.data();
    const auto mask=_mm256_set1_epi8(15);
    for (unsigned r=0;r<m.rows;r++) {
        __m256 acc[N]{};
        __m128 bias[N]{};
        for (unsigned k=0;k<cols/256;k++,w+=144) {
            uint16_t scale,minimum;
            memcpy(&scale,w,2);
            memcpy(&minimum,w+2,2);
            const float d=_cvtsh_ss(scale), dmin=_cvtsh_ss(minimum);
            const auto factors=l1::coefficients(w);
            const auto scales=_mm256_broadcastsi128_si256(_mm256_castsi256_si128(factors));
            __m256i inner[N]{};
            for (int part=0;part<4;part++) {
                const auto bytes=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w+16+32*part));
                const auto lo=_mm256_and_si256(bytes,mask);
                const auto hi=_mm256_and_si256(_mm256_srli_epi16(bytes,4),mask);
                const auto a=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x0100+0x0404*part));
                const auto b=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x0302+0x0404*part));
                for (unsigned j=0;j<N;j++) {
                    const auto *x=q[j].bytes+k*292+4+64*part;
                    const auto l=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
                    const auto h=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x+32));
                    const auto p=_mm256_madd_epi16(a,_mm256_maddubs_epi16(lo,l));
                    const auto t=_mm256_madd_epi16(b,_mm256_maddubs_epi16(hi,h));
                    inner[j]=_mm256_add_epi32(inner[j],_mm256_add_epi32(p,t));
                }
            }
            for (unsigned j=0;j<N;j++) {
                const auto *x=q[j].bytes+k*292;
                float s;
                memcpy(&s,x,4);
                const auto sums=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x+260));
                const auto group=_mm_hadd_epi16(_mm256_castsi256_si128(sums),
                                               _mm256_extracti128_si256(sums,1));
                const auto offset=_mm_madd_epi16(_mm256_extracti128_si256(factors,1),group);
                bias[j]=_mm_fmadd_ps(_mm_set1_ps(-s*dmin),_mm_cvtepi32_ps(offset),bias[j]);
                acc[j]=_mm256_fmadd_ps(_mm256_set1_ps(s*d),_mm256_cvtepi32_ps(inner[j]),acc[j]);
            }
        }
        for (unsigned j=0;j<N;j++) {
            const auto z=_mm_add_ps(_mm256_castps256_ps128(acc[j]),_mm256_extractf128_ps(acc[j],1));
            out[j][r]=l1::sum4(z)+l1::sum4(bias[j]);
        }
    }
}
#undef BMLX_FUSED_AVX2
#endif

using Project=void (*)(const Matrix &,unsigned,const Prepared *,float **);
inline Project kernel(unsigned n) {
    check(n>=2 && n<=8,"fused group size");
#if defined(__x86_64__) && defined(__GNUC__)
    static const Project table[]={project<2>,project<3>,project<4>,project<5>,
                                  project<6>,project<7>,project<8>};
    return table[n-2];
#else
    throw std::runtime_error("fused AVX2 unavailable");
#endif
}
} // namespace bmlx::fused
