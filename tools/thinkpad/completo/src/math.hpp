#pragma once
#include "model.hpp"
#include "team.hpp"
#include "../../../qwen4/l1_dot.hpp"

namespace q4 {
using Floats=vector<float>;
inline float half(const B *p){uint16_t bits;memcpy(&bits,p,2);return _cvtsh_ss(bits);}
inline float bf16(const B *p){U u=0;memcpy(reinterpret_cast<B*>(&u)+2,p,2);float f;memcpy(&f,&u,4);return f;}
inline float roundedBf(float x){
    U u;memcpy(&u,&x,4);u=(u+0x7fffu+((u>>16)&1))&0xffff0000u;
    float f;memcpy(&f,&u,4);return f;
}
inline float halfRound(float x){return _cvtsh_ss(_cvtss_sh(x,0));}
inline float sigmoid(float x){return 1.0f/(1.0f+std::exp(-x));}
// Range reduction by ln(2), followed by a quintic for exp(r)-1. The
// single-precision polynomial coefficients are from Arm's optimized expf.
// Keep the library fallback for the subnormal / overflow ranges.
inline __m256 exp8(__m256 x){
    auto v=[](float x){return _mm256_set1_ps(x);};
    auto m=_mm256_fmadd_ps(x,v(0x1.715476p+0f),v(0x1.8p23f));
    auto n=_mm256_sub_ps(m,v(0x1.8p23f));
    auto r=_mm256_fnmadd_ps(n,v(0x1.62e4p-1f),x);
    r=_mm256_fnmadd_ps(n,v(0x1.7f7d1cp-20f),r);
    auto sq=_mm256_mul_ps(r,r);
    auto high=_mm256_fmadd_ps(v(0x1.0e4020p-7f),r,v(0x1.573e2ep-5f));
    auto mid=_mm256_fmadd_ps(v(0x1.555e66p-3f),r,v(0x1.fffdb6p-2f));
    auto low=_mm256_mul_ps(v(0x1.ffffecp-1f),r);
    auto poly=_mm256_fmadd_ps(_mm256_fmadd_ps(high,sq,mid),sq,low);
    auto bits=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n),_mm256_set1_epi32(127)),23);
    auto power=_mm256_castsi256_ps(bits);
    auto result=_mm256_fmadd_ps(poly,power,power);
    auto large=_mm256_cmp_ps(_mm256_andnot_ps(v(-0.f),n),v(126),_CMP_GT_OQ);
    if(int mask=_mm256_movemask_ps(large)){
        alignas(32) float a[8],b[8];_mm256_store_ps(a,x);_mm256_store_ps(b,result);
        for(int i=0;i<8;++i)if(mask&(1<<i))b[i]=std::exp(a[i]);
        result=_mm256_load_ps(b);
    }
    return result;
}
inline void activate(float *dst,const float *in,U n,float scale=1,const float *up=nullptr){
    for(U i=0;i<n;i+=8){
        auto x=_mm256_mul_ps(_mm256_loadu_ps(in+i),_mm256_set1_ps(scale));
        auto e=exp8(_mm256_sub_ps(_mm256_setzero_ps(),x));
        auto y=_mm256_div_ps(x,_mm256_add_ps(_mm256_set1_ps(1),e));
        if(up)y=_mm256_mul_ps(y,_mm256_loadu_ps(up+i));
        _mm256_storeu_ps(dst+i,y);
    }
}
inline float sum8(__m256 v){
    return bmlx::l1::sum4(_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1)));
}
inline float reduce4(__m256 a,__m256 b,__m256 c,__m256 d){
    auto s=_mm256_add_ps(_mm256_add_ps(a,c),_mm256_add_ps(b,d));
    auto t=_mm_add_ps(_mm256_castps256_ps128(s),_mm256_extractf128_ps(s,1));
    t=_mm_hadd_ps(t,t);
    return _mm_cvtss_f32(_mm_hadd_ps(t,t));
}
// With multiple input columns, keep a vector accumulator per column while
// streaming through one weight row. Protect the summation order across tiles.
template<bool brain>
inline void matrixRow(const B *w,const float *x,U n,float *out,U stride,U batch){
    for(U b=0;b<batch;b+=4){
        __m256 acc[4]{};
        U count=std::min(4u,batch-b);
        for(U i=0;i<n;i+=8){
            __m256 weight;
            if constexpr(brain){
                auto h=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+2*i));
                weight=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h),16));
            }else weight=_mm256_loadu_ps(reinterpret_cast<const float*>(w)+i);
            for(U j=0;j<count;++j)
                acc[j]=_mm256_fmadd_ps(weight,_mm256_loadu_ps(x+n*(b+j)+i),acc[j]);
        }
        for(U j=0;j<count;++j)out[(b+j)*stride]=sum8(acc[j]);
    }
}
// All widths consumed by these dot products are complete multiples of 32.
inline float dot(const float *x,const float *y,U n){
    __m256 acc[4]{};
    for(U i=0;i<n;i+=32)
        for(U j=0;j<4;++j)
            acc[j]=_mm256_fmadd_ps(_mm256_loadu_ps(x+i+8*j),_mm256_loadu_ps(y+i+8*j),acc[j]);
    return reduce4(acc[0],acc[1],acc[2],acc[3]);
}
inline float dotBF(const B *w,const float *x,U n){
    __m256 acc[4]{};
    for(U i=0;i<n;i+=32){
        for(U j=0;j<4;++j){
            auto h=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+2*(i+8*j)));
            auto f=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h),16));
            acc[j]=_mm256_add_ps(acc[j],_mm256_mul_ps(f,_mm256_loadu_ps(x+i+8*j)));
        }
    }
    return sum8(_mm256_add_ps(_mm256_add_ps(acc[0],acc[2]),_mm256_add_ps(acc[1],acc[3])));
}
inline void rms(const float *x,const float *w,float *out,U n,float eps=1.0e-6f){
    double s=0;
    for(U i=0;i<n;++i)s+=double(x[i]*x[i]);
    float a=1.f/std::sqrt(float(s/n)+eps);
    if(w)for(U i=0;i<n;++i)out[i]=(x[i]*a)*w[i];
    else for(U i=0;i<n;++i)out[i]=x[i]*a;
}
inline void unit(float *x,U n){
    rms(x,nullptr,x,n,1.e-6f/n);
    float a=1.f/std::sqrt(float(n));
    for(U i=0;i<n;++i)x[i]*=a;
}
inline void embedding(const B *data,float *out){
    for(U block=0;block<Width/32;++block,data+=34){
        const float scale=half(data);
        for(U i=0;i<32;++i)*out++=scale*int8_t(data[2+i]);
    }
}
inline void ngram(const B *p,float *out){
    constexpr int code[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for(int block=0;block<4;++block,p+=18,out+=32){
        const float d=half(p);
        for(U i=0;i<16;++i){out[i]=d*code[p[i+2]&15];out[16+i]=d*code[p[i+2]>>4];}
    }
}
struct Q8Input {float d;int8_t qs[32];};
inline void quant8(const float *x,Q8Input *dst,U n){
    for(U i=0;i<n;i+=32,x+=32,++dst){
        __m256 v[4],mx=_mm256_setzero_ps();
        for(U j=0;j<4;++j){
            v[j]=_mm256_loadu_ps(x+8*j);
            mx=_mm256_max_ps(mx,_mm256_andnot_ps(_mm256_set1_ps(-0.f),v[j]));
        }
        auto m=_mm_max_ps(_mm256_castps256_ps128(mx),_mm256_extractf128_ps(mx,1));
        m=_mm_max_ps(m,_mm_movehl_ps(m,m));m=_mm_max_ss(m,_mm_movehdup_ps(m));
        float hi=_mm_cvtss_f32(m);
        dst->d=halfRound(hi/127.f);
        auto scale=_mm256_set1_ps(hi?127.f/hi:0.f);
        __m256i z[4];
        for(U j=0;j<4;++j)z[j]=_mm256_cvtps_epi32(_mm256_mul_ps(v[j],scale));
        auto a=_mm256_packs_epi32(z[0],z[1]),b=_mm256_packs_epi32(z[2],z[3]);
        auto bytes=_mm256_permutevar8x32_epi32(_mm256_packs_epi16(a,b),
                                              _mm256_setr_epi32(0,4,1,5,2,6,3,7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst->qs),bytes);
    }
}
inline float dotQ8(const B *w,const Q8Input *x,U n){
    auto acc=_mm256_setzero_ps();
    for(U j=0;j<n;j+=32,w+=34,++x){
        auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+2));
        auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->qs));
        auto sums=_mm256_maddubs_epi16(_mm256_abs_epi8(a),_mm256_sign_epi8(b,a));
        auto ints=_mm256_madd_epi16(sums,_mm256_set1_epi16(1));
        acc=_mm256_fmadd_ps(_mm256_set1_ps(half(w)*x->d),_mm256_cvtepi32_ps(ints),acc);
    }
    return sum8(acc);
}
struct KInput {float scale;int8_t value[256];int16_t sums[16];};
static_assert(sizeof(KInput)==292);
inline void quantK(const float *x,KInput *dst,U n){
    for(U i=0;i<n;i+=256,x+=256,++dst){
        float peak=0;
        for(U j=0;j<256;++j)if(std::abs(x[j])>std::abs(peak))peak=x[j];
        const float scale=peak?-127.f/peak:0.f;
        dst->scale=peak?1.f/scale:0.f;
        for(U j=0;j<16;++j){
            int sum=0;
            for(U k=j*16;k<(j+1)*16;++k){
                int v=_mm_cvtss_si32(_mm_set_ss(x[k]*scale));
                sum+=v;dst->value[k]=int8_t(v);
            }
            dst->sums[j]=int16_t(sum);
        }
    }
}
struct Stats {
    L denseTiles=0,denseRows=0,expertTiles=0,expertRows=0,experts=0,pairs=0;
    L evalTokens=0,logits=0,sparseQueries=0;
};
class Math {
protected:
    Model &model;
    Team team;
    vector<Q8Input> int8;
    Floats rounded;
public:
    Stats stats;
    explicit Math(Model &m):model(m){}
    void mat(U l,Slot s,const float *x,float *out,U batch=1){
        const auto &t=model.get(l,s);
        U n=t.cols;
        check(batch && n%32==0 && (t.type==Q8||t.type==Float||t.type==BF16),"Matriz de proyección.");
        if(t.type==Q8){
            int8.resize(batch*n/32);
            quant8(x,int8.data(),batch*n);
        }else if(t.type==BF16){
            rounded.resize(batch*n);
            for(U j=0;j<batch*n;++j)rounded[j]=roundedBf(x[j]);
            x=rounded.data();
        }
        stats.denseTiles+=t.count;stats.denseRows+=L(t.rows)*batch;
        team.run(t.count,[&](U first,U last){
            for(U j=first;j<last;++j){
                const auto &d=model.blocks[t.first+j];
                const B *tile=model.tile(t.first+j);
                if(t.type!=Q8 && batch>1 && t.rows>1){
                    for(U r=0;r<d.count;++r){
                        if(t.type==BF16)matrixRow<true>(tile+r*t.stride,x,n,out+d.row+r,t.rows,batch);
                        else matrixRow<false>(tile+r*t.stride,x,n,out+d.row+r,t.rows,batch);
                    }
                    continue;
                }
                for(U b=0;b<batch;++b){
                    const B *w=tile;
                    float *y=out+t.rows*b+d.row;
                    if(t.type==Q8){
                        auto *input=int8.data()+n/32*b;
                        for(U r=0;r<d.count;++r,w+=t.stride)y[r]=dotQ8(w,input,n);
                    }else if(t.type==BF16){
                        for(U r=0;r<d.count;++r,w+=t.stride)y[r]=dotBF(w,x+n*b,n);
                    }else{
                        for(U r=0;r<d.count;++r,w+=t.stride)y[r]=dot(reinterpret_cast<const float*>(w),x+n*b,n);
                    }
                }
            }
        });
    }
    void expert(U key,const KInput *x1,float *y1,const KInput *x2=nullptr,float *y2=nullptr){
        const B *weights=model.expert(key);
        const auto &plan=model.plan.routing.schedule;
        alignas(64) float gate[2][Hidden],up[2][Hidden];
        alignas(64) KInput act[2][Hidden/256];
        const U count=x2?2:1;
        auto project=[&](const ssd::Fragment &f,const KInput *input,float *y,U width){
            const B *w=weights+f.data;
            for(U j=0;j<f.rows;++j,w+=f.stride)
                y[f.row+j]=bmlx::l1::dot<false>(w,reinterpret_cast<const B*>(input),width);
        };
        for(U j=0;j<ssd::pairs*2;j+=2)for(U b=0;b<count;++b){
            project(plan[j],b?x2:x1,gate[b],Width);
            project(plan[j+1],b?x2:x1,up[b],Width);
        }
        for(U b=0;b<count;++b){
            activate(gate[b],gate[b],Hidden,1.f,up[b]);
            quantK(gate[b],act[b],Hidden);
        }
        for(U j=ssd::pairs*2;j<ssd::records;++j)for(U b=0;b<count;++b)
            project(plan[j],act[b],b?y2:y1,Hidden);
    }
};
} // namespace q4
