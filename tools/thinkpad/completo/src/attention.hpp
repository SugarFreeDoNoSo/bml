#pragma once
#include "math.hpp"
#include <numeric>
namespace q4 {
// One sequence. State is private to a conversation. The three ring rows keep
// past pre-convolution channels, and each value head owns a 128 x 128 matrix.
struct RecurrentState {
    Floats history,state;
    RecurrentState():history(3*8192),state(32*128*128){}
};
struct AttentionState {
    Floats key,value,pooled;
    array<float,128> partial{};
};
inline float keyScore(const float *q,const float *k){
    __m256 a[4]{};
    for(U i=0;i<256;i+=32)for(U j=0;j<4;++j){
        const U p=i+8*j;
        a[j]=_mm256_fmadd_ps(_mm256_loadu_ps(q+p),_mm256_loadu_ps(k+p),a[j]);
    }
    return sum8(_mm256_add_ps(_mm256_add_ps(a[0],a[1]),_mm256_add_ps(a[2],a[3])))/16.f;
}
inline void rope(float *x,U pos,const Program &p){
    // For text all three interleaved position coordinates are equal.
    float frequency=float(pos);
    const U halfDim=p.rope/2;
    const float ratio=std::pow(p.theta,-2.f/p.rope);
    for(U i=0;i<halfDim;++i){
        const float co=std::cos(frequency),si=std::sin(frequency);
        float a=x[i],b=x[i+halfDim];
        x[i]=std::fma(a,co,-(b*si));x[i+halfDim]=std::fma(a,si,b*co);
        frequency*=ratio;
    }
}
inline void updateHead(float *state,const float *q,const float *k,const float *v,
                       float decay,float beta,float *out){
    const float scale=1.f/std::sqrt(128.f);
    auto fade=_mm256_set1_ps(decay);
    for(U j=0;j<128;++j){
        float *w=state+j*128;
        __m256 keydot[4]{},querydot[4]{};
        for(U i=0;i<128;i+=8){
            auto x=_mm256_mul_ps(_mm256_loadu_ps(w+i),fade);
            _mm256_storeu_ps(w+i,x);
            auto &a=keydot[(i/8)%4];
            a=_mm256_fmadd_ps(x,_mm256_loadu_ps(k+i),a);
        }
        const float pred=reduce4(keydot[0],keydot[1],keydot[2],keydot[3]);
        auto delta=_mm256_set1_ps((v[j]-pred)*beta);
        for(U i=0;i<128;i+=8){
            auto x=_mm256_fmadd_ps(delta,_mm256_loadu_ps(k+i),_mm256_loadu_ps(w+i));
            _mm256_storeu_ps(w+i,x);
            auto &a=querydot[(i/8)%4];
            a=_mm256_fmadd_ps(x,_mm256_loadu_ps(q+i),a);
        }
        out[j]=scale*reduce4(querydot[0],querydot[1],querydot[2],querydot[3]);
    }
}
class Attention:public Math {
    array<std::unique_ptr<RecurrentState>,Layers> recurrent;
    array<AttentionState,Layers> full;
    Floats q,k,v,ba,z,attention,idxQ,idxK;
    void select(AttentionState &s,U l,U b,U pos,vector<U> &list){
        const auto &p=model.plan;
        for(U j=0;j<128;++j)s.partial[j]+=halfRound(idxK[b*128+j]);
        const U count=(pos+1)/4;
        if((pos+1)%4==0){
            const size_t start=s.pooled.size();
            s.pooled.resize(start+128);
            float *key=s.pooled.data()+start;
            for(U j=0;j<128;++j)key[j]=s.partial[j]*0.25f;
            s.partial.fill(0);
            rms(key,model.fp(l,IndexerKNorm),key,128);
            rope(key,pos-3,p);
            for(U j=0;j<128;++j)key[j]=halfRound(key[j]);
        }
        if(count<=p.top/p.pool)return; // every complete pool and any tail are visible
        ++stats.sparseQueries;
        float *query=idxQ.data()+b*512;
        for(U h=0;h<4;++h){
            float *x=query+h*128;
            rms(x,model.fp(l,IndexerQNorm),x,128);
            rope(x,pos,p);
        }
        vector<float> scores(count);
        vector<U> order(count);std::iota(order.begin(),order.end(),0u);
        for(U i=0;i<count;++i){
            float sum=0;
            for(U h=0;h<4;++h){
                float score=dot(query+128*h,s.pooled.data()+128*i,128);
                sum=std::fma(std::max(0.f,score),1.f/std::sqrt(128.f),sum);
            }
            scores[i]=sum;
        }
        const U n=p.top/p.pool;
        std::partial_sort(order.begin(),order.begin()+n,order.end(),
                          [&](U a,U b){return scores[a]>scores[b];});
        order.resize(n);std::sort(order.begin(),order.end());
        for(U pool:order)for(U j=0;j<4;++j)list.push_back(4*pool+j);
        for(U j=pos+1;j>count*4;)list.push_back(--j);
    }
protected:
    explicit Attention(Model &m):Math(m){}
    void clearAttention(){
        for(auto &s:recurrent)s.reset();
        for(auto &s:full)s=AttentionState{};
    }
    void linear(U l,U position,U n,const float *x,float *out){
        if(!recurrent[l])recurrent[l]=std::make_unique<RecurrentState>();
        auto &state=*recurrent[l];
        q.resize(n*12288);ba.resize(n*64);attention.resize(n*4096);
        mat(l,AttnQkvGate,x,q.data(),n);mat(l,SsmBetaAlpha,x,ba.data(),n);
        const float *decay=model.fp(l,SsmA),*bias=model.fp(l,SsmDtBias),*weight=model.fp(l,SsmNorm);
        const auto &filter=model.get(l,SsmConv1D);
        team.run(32,[&](U lo,U hi){
            for(U t=0;t<n;++t){
                float *input=q.data()+t*12288;
                U oldest=(position+t)%3;
                const float *a=state.history.data()+oldest*8192;
                const float *b=state.history.data()+((oldest+1)%3)*8192;
                const float *c=state.history.data()+((oldest+2)%3)*8192;
                for(U g=lo;g<hi;++g){
                    const auto *kernel=reinterpret_cast<const float*>(model.row(filter,g*256));
                    for(U j=0;j<256;++j,kernel+=4){
                        U i=g*256+j;
                        float r=a[i]*kernel[0]+b[i]*kernel[1]+c[i]*kernel[2]+input[i]*kernel[3];
                        state.history[oldest*8192+i]=input[i];input[i]=r;
                    }
                    activate(input+g*256,input+g*256,256);
                    if(g<16){
                        unit(input+g*256,128);unit(input+g*256+128,128);
                    }
                }
            }
        });
        team.run(32,[&](U lo,U hi){
            for(U h=lo;h<hi;++h)for(U t=0;t<n;++t){
                const float *row=q.data()+t*12288;
                const float *query=row+(h%16)*128,*key=query+2048;
                const float *value=row+4096+h*128,*gate=row+8192+h*128;
                float *dst=attention.data()+4096*t+128*h;
                float beta=sigmoid(ba[t*64+h]);
                float alpha=ba[t*64+32+h]+bias[h];
                float softplus=alpha>20.f?alpha:std::log1p(std::exp(alpha));
                updateHead(state.state.data()+h*128*128,query,key,value,
                           std::exp(decay[h]*softplus),beta,dst);
                rms(dst,weight,dst,128);
                for(U j=0;j<128;++j)dst[j]*=sigmoid(gate[j]);
            }
        });
        mat(l,SsmOut,attention.data(),out,n);
    }
    void dense(U l,U position,U n,const float *x,float *out){
        auto &cache=full[l];
        check(cache.key.size()==size_t(position)*512,"Posición de atención incorrecta.");
        cache.key.resize((position+n)*512);cache.value.resize((position+n)*512);
        q.resize(n*8192);k.resize(n*512);v.resize(n*512);attention.resize(n*4096);
        idxK.resize(n*128);idxQ.resize(n*512);
        mat(l,IndexerKProj,x,idxK.data(),n);mat(l,IndexerQProj,x,idxQ.data(),n);
        mat(l,AttnQ,x,q.data(),n);mat(l,AttnK,x,k.data(),n);mat(l,AttnV,x,v.data(),n);
        const float *qn=model.fp(l,AttnQNorm),*kn=model.fp(l,AttnKNorm);
        vector<vector<U>> selection(n);
        for(U b=0;b<n;++b){
            U pos=position+b;
            select(cache,l,b,pos,selection[b]);
            for(U h=0;h<2;++h){
                float *key=k.data()+512*b+256*h;
                rms(key,kn,key,256);rope(key,pos,model.plan);
            }
            for(U i=0;i<512;++i){
                cache.key[pos*512+i]=halfRound(k[b*512+i]);
                cache.value[pos*512+i]=halfRound(v[b*512+i]);
            }
        }
        team.run(16*n,[&](U lo,U hi){
            for(U i=lo;i<hi;++i){
                const U b=i/16,head=i%16;
                const auto &list=selection[b];
                U rows=list.empty()?position+b+1:U(list.size());
                check(rows<=2051,"Selección QSA inválida.");
                float *query=q.data()+i*512,*result=attention.data()+i*256;
                rms(query,qn,query,256);rope(query,position+b,model.plan);
                const float *keys=cache.key.data()+(head/8)*256;
                const float *values=cache.value.data()+(head/8)*256;
                // QSA visits complete pools in order, then the unpooled tail
                // from newest to oldest. Online softmax keeps one live row.
                const U complete=rows/4*4;
                float high=-INFINITY,sum=0;
                std::fill_n(result,256,0.f);
                for(U j=0;j<rows;++j){
                    U r=list.empty()?(j<complete?j:rows-1-(j-complete)):list[j];
                    const float score=keyScore(query,keys+r*512);
                    float prob=1.f,rescale=1.f;
                    if(score>high){
                        rescale=std::exp(high-score);high=score;
                        for(U j=0;j<256;++j)result[j]*=rescale;
                    }else prob=std::exp(score-high);
                    sum=std::fma(sum,rescale,prob);
                    const float *y=values+r*512;
                    auto w=_mm256_set1_ps(prob);
                    for(U r=0;r<256;r+=8)_mm256_storeu_ps(result+r,
                        _mm256_fmadd_ps(w,_mm256_loadu_ps(y+r),_mm256_loadu_ps(result+r)));
                }
                float factor=1.f/sum;
                for(U j=0;j<256;++j)result[j]=(result[j]*factor)*sigmoid(query[j+256]);
            }
        });
        mat(l,AttnOutput,attention.data(),out,n);
    }
};
} // namespace q4
