#pragma once
#ifdef BMLX_STANDALONE
#include "check.hpp"
#include <cstdint>
#include <cstring>
#else
#include "wire.hpp"
#endif
#include <string>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace bmlx::l1 {
using Dot = float (*)(const unsigned char *,const unsigned char *,int);

// Q4_K blocks contain two half scales, 12 packed scale/min bytes and 128
// nibbled pairs. Q8_K blocks contain a float scale, 256 bytes and 16 sums.
// Preserve the eight dot and four minimum lanes of the pinned GGML CPU path.
#if defined(__x86_64__) && defined(__GNUC__)
#define BMLX_YMM __attribute__((target("avx2,fma,f16c")))
#define BMLX_ZMM __attribute__((target("avx2,fma,f16c,avx512f,avx512bw")))

BMLX_YMM inline __m256i coefficients(const unsigned char *x) {
    uint32_t lo,hi,shared;
    std::memcpy(&lo,x+4,4);
    std::memcpy(&hi,x+8,4);
    std::memcpy(&shared,x+12,4);
    auto upper=[](uint32_t bits){return (bits>>2)&0x30303030u;};
    const uint32_t a=(shared&0x0f0f0f0fu)|upper(lo);
    const uint32_t b=((shared>>4)&0x0f0f0f0fu)|upper(hi);
    return _mm256_cvtepu8_epi16(_mm_setr_epi32(lo&0x3f3f3f3f,a,hi&0x3f3f3f3f,b));
}

BMLX_YMM inline __m256i product256(const unsigned char *x,const unsigned char *y,__m128i s) {
    const auto mask=_mm256_set1_epi8(15);
    const auto scales=_mm256_broadcastsi128_si256(s);
    __m256i result=_mm256_setzero_si256();
    for (int i=0;i<4;i++) {
        const auto input=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x+32*i));
        auto lo=_mm256_and_si256(input,mask);
        auto hi=_mm256_and_si256(_mm256_srli_epi16(input,4),mask);
        auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(y+64*i));
        auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(y+64*i+32));
        auto sa=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x0100+0x0404*i));
        auto sb=_mm256_shuffle_epi8(scales,_mm256_set1_epi16(0x0302+0x0404*i));
        result=_mm256_add_epi32(result,_mm256_madd_epi16(sa,_mm256_maddubs_epi16(lo,a)));
        result=_mm256_add_epi32(result,_mm256_madd_epi16(sb,_mm256_maddubs_epi16(hi,b)));
    }
    return result;
}

BMLX_ZMM inline __m256i product512(const unsigned char *x,const unsigned char *y,__m128i s) {
    __m512i result=_mm512_setzero_si512();
    auto scales=_mm512_maskz_broadcast_i32x4(0xffff,s);
    for (int i=0;i<4;i++) {
        auto bytes=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x+32*i));
        auto v=_mm512_maskz_broadcast_i64x4(0xff,bytes);
        v=_mm512_mask_srli_epi16(v,0xffff0000u,v,4);
        auto coeff=_mm512_mask_set1_epi16(_mm512_set1_epi16(0x0100+0x0404*i),
                                          0xffff0000u,0x0302+0x0404*i);
        auto products=_mm512_maddubs_epi16(_mm512_and_si512(v,_mm512_set1_epi8(15)),
                                           _mm512_loadu_si512(y+64*i));
        result=_mm512_add_epi32(result,_mm512_madd_epi16(products,_mm512_shuffle_epi8(scales,coeff)));
    }
    return _mm256_add_epi32(_mm512_maskz_extracti64x4_epi64(255,result,0),
                            _mm512_maskz_extracti64x4_epi64(255,result,1));
}

BMLX_YMM inline float sum4(__m128 a) {
    a=_mm_add_ps(a,_mm_movehl_ps(a,a));
    return _mm_cvtss_f32(_mm_add_ss(a,_mm_movehdup_ps(a)));
}

template<bool wide>
BMLX_YMM inline float dot(const unsigned char *x,const unsigned char *y,int cols) {
    auto acc=_mm256_setzero_ps();
    auto bias=_mm_setzero_ps();
    for (int k=0;k<cols;k+=256,x+=144,y+=292) {
        float d;
        uint16_t scale,minimum;
        std::memcpy(&d,y,4);
        std::memcpy(&scale,x,2);
        std::memcpy(&minimum,x+2,2);
        auto factors=coefficients(x);
        auto sums=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(y+260));
        auto grouped=_mm_hadd_epi16(_mm256_castsi256_si128(sums),_mm256_extracti128_si256(sums,1));
        auto offset=_mm_madd_epi16(_mm256_extracti128_si256(factors,1),grouped);
        bias=_mm_fmadd_ps(_mm_set1_ps(-d*_cvtsh_ss(minimum)),_mm_cvtepi32_ps(offset),bias);
        auto sc=_mm256_castsi256_si128(factors);
        auto inner=wide?product512(x+16,y+4,sc):product256(x+16,y+4,sc);
        acc=_mm256_fmadd_ps(_mm256_set1_ps(d*_cvtsh_ss(scale)),_mm256_cvtepi32_ps(inner),acc);
    }
    return sum4(_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)))+sum4(bias);
}
#undef BMLX_YMM
#undef BMLX_ZMM
#endif

inline bool supported_isa(bool wide) {
#if defined(__x86_64__) && defined(__GNUC__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c") && (!wide ||
           (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")));
#else
    (void)wide;
    return false;
#endif
}

inline Dot select_dot(const std::string &name) {
    if (name=="ggml") return nullptr;
    check(name=="avx2" || name=="avx512","unknown L1 kernel");
    check(supported_isa(name=="avx512"),"unsupported L1 kernel");
#if defined(__x86_64__) && defined(__GNUC__)
    return name=="avx2" ? dot<false> : dot<true>;
#else
    throw std::runtime_error("x86 SIMD required");
#endif
}
} // namespace bmlx::l1
