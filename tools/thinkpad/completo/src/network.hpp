#pragma once
#include "attention.hpp"
#include "tokenizer.hpp"

namespace q4 {
struct Interrupted:std::exception {
    const char *what()const noexcept override{return "Generación detenida.";}
};
struct Route {U id;float weight;};
struct Group {U first,second;};
class Network:public Attention {
    static constexpr U HC=Width*4;
    Floats state,mixed,block,normalized,low,gate,injection;
    Floats pleHistory,pleE,pleK,pleV,pleG,pleNorm;
    Floats router,sharedGate,sharedUp,shared,projected;
    vector<Route> choices;
    vector<Group> work;
    vector<KInput> inputs;
    Tokens processed;
    void cancelPoint()const{if(cancel && cancel->load(std::memory_order_relaxed))throw Interrupted();}
    void hyper(U l,U n,bool ffn){
        bool final=l==GlobalLayer;
        auto norm=final?OutputHcNorm:ffn?HcFfnNorm:HcAttnNorm;
        auto down=final?OutputHcDown:ffn?HcFfnDownInject:HcAttnDownInject;
        auto up=final?OutputHcUp:ffn?HcFfnUp:HcAttnUp;
        const float *w=model.fp(l,norm);
        normalized.resize(HC*n);gate.resize(HC*n);low.resize(260*n);
        injection.resize(4*n);mixed.resize(Width*n);
        team.run(4*n,[&](U lo,U hi){
            for(U j=lo;j<hi;++j)
                rms(state.data()+j*Width,w+(j%4)*Width,normalized.data()+j*Width,Width);
        });
        mat(l,down,normalized.data(),low.data(),n);
        for(U b=0;b<n;++b){
            const float *src=low.data()+b*(final?256:260);
            if(!final)for(U j=0;j<4;++j)injection[b*4+j]=2.f*sigmoid(src[256+j]*0.25f);
            activate(low.data()+b*256,src,256,0.25f);
        }
        mat(l,up,low.data(),gate.data(),n);
        team.run(Width*n,[&](U lo,U hi){
            for(U i=lo;i<hi;++i){
                U k=i/Width*HC+i%Width;
                float sum=0;
                for(U j=0;j<4;++j,k+=Width)sum+=normalized[k]*sigmoid(gate[k]);
                mixed[i]=sum*0.25f;
            }
        });
    }
    void residual(U n){
        for(U b=0;b<n;++b)for(U s=0;s<4;++s){
            float w=injection[b*4+s];float *r=state.data()+b*HC+s*Width;
            const float *v=block.data()+b*Width;
            for(U i=0;i<Width;++i)r[i]+=v[i]*w;
        }
    }
    void ple(U l,U pos,U n){
        const auto &p=model.plan;
        if(pleHistory.empty())pleHistory.resize(9*HC);
        pleE.resize(n*Width);pleK.resize(n*HC);pleV.resize(n*Width);
        pleG.resize(n*HC);pleNorm.resize(n*HC);
        const auto &embed=model.get(GlobalLayer,PerLayerTokenEmbd);
        for(U b=0;b<n;++b){
            L hash=processed[pos+b]*p.multipliers[0];
            bool cut=false;
            for(U j=1;j<=2;++j){
                U previous=pos+b>=j?processed[pos+b-j]:p.pad;
                cut=cut||previous==p.pad;
                hash^=L(cut?p.pad:previous)*p.multipliers[j];
                for(U i=(j-1)*8;i<j*8;++i){
                    U row=U(hash%p.buckets[i])+p.offsets[i];
                    ngram(model.row(embed,row),pleE.data()+b*Width+i*128);
                }
            }
        }
        mat(l,PleKey,pleE.data(),pleK.data(),n);
        mat(l,PleValue,pleE.data(),pleV.data(),n);
        auto *kw=model.fp(l,PleNormKey),*qw=model.fp(l,PleNormQuery),*cw=model.fp(l,PleNormConv);
        const auto &f=model.get(l,PleConv1D);
        team.run(4,[&](U lo,U hi){
            alignas(64) float query[Width];
            for(U b=0;b<n;++b)for(U s=lo;s<hi;++s){
                U start=b*HC+s*Width;
                float *key=pleK.data()+start,*norm=pleNorm.data()+start,*g=pleG.data()+start;
                rms(key,kw+s*Width,key,Width);
                rms(state.data()+start,qw+s*Width,query,Width);
                double total=0;
                for(U i=0;i<Width;++i)total+=key[i]*query[i];
                float score=float(total)*(1.f/std::sqrt(float(Width)));
                float alpha=sigmoid(score==0?0:std::copysign(std::sqrt(std::max(std::abs(score),1.e-6f)),score));
                for(U i=0;i<Width;++i)g[i]=alpha*pleV[b*Width+i];
                rms(g,cw+s*Width,norm,Width);
                U slot=(pos+b)%9;
                const B *filter=model.row(f,s*Width);
                alignas(32) float conv[Width];
                for(U i=0;i<Width;++i,filter+=8){
                    U channel=s*Width+i;float y=0;
                    for(U h=0;h<3;++h)y=std::fma(bf16(filter+2*h),pleHistory[((slot+3*h)%9)*HC+channel],y);
                    y=std::fma(bf16(filter+6),norm[i],y);
                    pleHistory[slot*HC+channel]=norm[i];
                    conv[i]=y;
                }
                activate(conv,conv,Width);
                for(U i=0;i<Width;++i)state[start+i]+=g[i]+conv[i];
            }
        });
    }
    void route(U l,U n){
        router.resize(256*n);choices.resize(8*n);work.clear();
        mat(l,FfnGateInp,mixed.data(),router.data(),n);
        inputs.resize(n*(Width/256));
        for(U b=0;b<n;++b){
            const float *raw=router.data()+b*256;
            // Select from the rounded probabilities. Two distinct logits can
            // collapse to the same float at the top-8 boundary. The reference
            // ranks all 256 entries with libstdc++'s descending argsort.
            const float peak=*std::max_element(raw,raw+256);
            float prob[256];double denominator=0;
            for(U j=0;j<256;j+=8){
                auto z=exp8(_mm256_sub_ps(_mm256_loadu_ps(raw+j),_mm256_set1_ps(peak)));
                _mm256_storeu_ps(prob+j,z);denominator+=sum8(z);
            }
            const float inv=float(1.0/denominator);
            for(float &p:prob)p*=inv;
            U ids[256];std::iota(ids,ids+256,0u);
            std::sort(ids,ids+256,[&](U a,U b){return prob[a]>prob[b];});
            double mass=0;
            for(U j=0;j<8;++j){
                float w=prob[ids[j]];
                choices[b*8+j]={ids[j],w};mass+=w;
            }
            check(mass>0 && std::isfinite(mass),"Probabilidad de ruta inválida.");
            for(U j=0;j<8;++j)choices[b*8+j].weight/=float(mass);
            quantK(mixed.data()+b*Width,inputs.data()+b*(Width/256),Width);
        }
        for(U b=0;b<n;b+=2){
            U used=0;
            for(U i=0;i<8;++i){
                U first=b*8+i,second=UINT32_MAX;
                if(b+1<n)for(U j=0;j<8;++j)if(choices[first].id==choices[b*8+8+j].id){
                    second=b*8+8+j;used|=1u<<j;break;
                }
                work.push_back({first,second});
            }
            if(b+1<n)for(U j=0;j<8;++j)if(!(used&(1u<<j)))work.push_back({b*8+8+j,UINT32_MAX});
        }
        stats.experts+=8*n;stats.pairs+=8*n-work.size();
        stats.expertTiles+=work.size()*ssd::tiles;
        stats.expertRows+=8*n*(Width+2*Hidden);
        projected.resize(n*8*Width);
        std::atomic<U> next{0};
        team.run(4,[&](U,U){
            for(U i=next.fetch_add(1);i<work.size();i=next.fetch_add(1)){
                cancelPoint();
                auto [a,b]=work[i];
                U key=l*256+choices[a].id;
                const auto *xa=inputs.data()+a/8*(Width/256);
                float *ya=projected.data()+a*Width;
                if(b!=UINT32_MAX)expert(key,xa,ya,inputs.data()+b/8*(Width/256),projected.data()+b*Width);
                else expert(key,xa,ya);
            }
        });
    }
    void ffn(U l,U n){
        route(l,n);
        sharedGate.resize(n*Hidden);sharedUp.resize(n*Hidden);shared.resize(n*Width);
        mat(l,FfnGateShexp,mixed.data(),sharedGate.data(),n);
        mat(l,FfnUpShexp,mixed.data(),sharedUp.data(),n);
        activate(sharedUp.data(),sharedGate.data(),n*Hidden,1.f,sharedUp.data());
        mat(l,FfnDownShexp,sharedUp.data(),shared.data(),n);
        float gains[32];
        mat(l,FfnGateInpShexp,mixed.data(),gains,n);
        for(U b=0;b<n;++b){
            float gain=sigmoid(gains[b]);
            float *y=block.data()+b*Width;
            std::fill_n(y,Width,0.f);
            for(U j=0;j<8;++j){
                U slot=8*b+j;
                float weight=choices[slot].weight;
                const float *src=projected.data()+slot*Width;
                for(U r=0;r<Width;++r)y[r]+=weight*src[r];
            }
            for(U r=0;r<Width;++r)y[r]+=gain*shared[b*Width+r];
        }
    }
public:
    std::atomic<bool> *cancel=nullptr;
    Floats logits;
    explicit Network(Model &m):Attention(m){}
    void clear(){
        clearAttention();pleHistory.clear();processed.clear();logits.clear();
    }
    U retain(const Tokens &tokens){
        if(processed.size()>=tokens.size() || !std::equal(processed.begin(),processed.end(),tokens.begin()))
            clear();
        return U(processed.size());
    }
    U size()const{return U(processed.size());}
    // Snapshot callbacks only exist in the developer comparison executable.
#ifdef BMLX_TRACE
    std::function<void(U,const char*,const float*,U)> trace;
#endif
    void forward(const U *ids,U n,bool output=true){
        const U pos=U(processed.size());
        check(n>=1 && n<=32 && pos+n<=model.plan.context,"Tamaño de lote o contexto no válido.");
        cancelPoint();
        processed.insert(processed.end(),ids,ids+n);
        state.resize(n*HC);block.resize(n*Width);
        auto &input=model.get(GlobalLayer,TokenEmbd);
        for(U b=0;b<n;++b){
            float *h=state.data()+b*HC;
            embedding(model.row(input,ids[b]),h);
            for(U s=1;s<4;++s)std::copy_n(h,Width,h+s*Width);
        }
        stats.evalTokens+=n;
        for(U l=0;l<Layers;++l){
            cancelPoint();
            if(model.plan.ops[l]&2)ple(l,pos,n);
            hyper(l,n,false);
#ifdef BMLX_TRACE
            if(trace)trace(l,"attn_mix",mixed.data(),Width);
#endif
            if(model.plan.ops[l]&1)dense(l,pos,n,mixed.data(),block.data());
            else linear(l,pos,n,mixed.data(),block.data());
#ifdef BMLX_TRACE
            if(trace)trace(l,"attn",block.data(),Width);
#endif
            residual(n);
            if(l==Layers-1 && n>1){
                // Only the last stream reaches the LM head. All KV/recurrent
                // states have already incorporated every row in the batch.
                std::copy_n(state.data()+(n-1)*HC,HC,state.data());
                n=1;
            }
            hyper(l,n,true);
            ffn(l,n);
            residual(n);
#ifdef BMLX_TRACE
            if(trace)trace(l,"ffn",block.data(),Width);
            if(trace)trace(l,"res",state.data(),HC);
#endif
        }
        if(output){
            cancelPoint();hyper(GlobalLayer,1,false);
            logits.resize(Words);
            mat(GlobalLayer,Output,mixed.data(),logits.data());
            ++stats.logits;
        }
    }
    U greedy()const{
        check(logits.size()==Words,"Faltan predicciones.");
        U best=0;
        for(U id=0;id<Words;++id){
            check(std::isfinite(logits[id]),"Predicción no finita.");
            if(logits[id]>logits[best])best=id;
        }
        return best;
    }
};
} // namespace q4
