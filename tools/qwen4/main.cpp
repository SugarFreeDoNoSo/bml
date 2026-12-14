#include "cluster.hpp"
#include "l1.hpp"
#include "fused.hpp"
#include <llama.h>
#include "observe.hpp"
#include <numeric>
using namespace bmlx;

// The native reference never constructs a custom operator.
static Cluster *remote=nullptr;
bool bmlx_enabled() {return remote!=nullptr;}

static void dispatch(ggml_tensor *dst,int ith,int nth,void *arg) {
    if (!remote->local && ith!=0) return;
    const int layer=int(reinterpret_cast<uintptr_t>(arg))-1;
    const auto *x=dst->src[0], *ids=dst->src[1];
    check(x->type==GGML_TYPE_F32 && x->ne[0]==width && x->ne[1]==1 &&
          x->ne[2]>0 && x->ne[3]==1 && ids->type==GGML_TYPE_I32 && ids->ne[0]==top &&
          ids->ne[1]==x->ne[2] && ids->nb[0]==4 && x->nb[0]==4 &&
          ggml_is_contiguous(dst) && dst->ne[2]==x->ne[2],"batch layout");
    if (!ith) {
        if (remote->cover) remote->coverage.consume(layer,int(x->ne[2]));
        observation.route(layer,ids,int(x->ne[2]));
    }
    if (remote->local) {
        // GGML owns the thread pool and synchronizes this node. Each thread
        // writes disjoint slots, even if two rows select the same expert.
        check(nth>=1 && nth<=nodes && ith>=0 && ith<nth,"local threads");
        const int64_t count=top*x->ne[2];
        if (!ith) {
            check(count<=UINT32_MAX-remote->sequence,"sequence overflow");
            remote->sequence+=count;
        }
        unsigned done=0;
        const auto &f=fused::current();
        if (f.cap) {
            remote->calls[ith]+=fused::dispatch(f,remote->bank.data()+layer*experts,ids,x,
                                                static_cast<float *>(dst->data),ith,nth);
            return;
        }
        const auto &tiles=l1::current();
        if (tiles.bytes) {
            for (int64_t r=0;r<x->ne[2];r+=2) {
                const auto *a=static_cast<const unsigned char *>(ids->data)+r*ids->nb[1];
                auto route=reinterpret_cast<const int32_t *>(a);
                auto next=r+1<x->ne[2]?reinterpret_cast<const int32_t *>(a+ids->nb[1]):nullptr;
                done+=l1::schedule(route,next,tiles.pair,ith,nth,[&](int e,int j,int other) {
                    check(e>=0 && e<experts,"L1 route");
                    auto row=[&](int k) {
                        return reinterpret_cast<const float *>(static_cast<const unsigned char *>(x->data)
                                                              +(r+k/top)*x->nb[2]);
                    };
                    auto slot=[&](int k){return static_cast<float *>(dst->data)+(r*top+k)*width;};
                    const float *inputs[]={row(j),other<0?nullptr:row(other)};
                    float *outputs[]={slot(j),other<0?nullptr:slot(other)};
                    l1::evaluate_rows(tiles,remote->bank[layer*experts+e],inputs,outputs,
                                      other<0?1:2,l1::stats[ith]);
                });
            }
            remote->calls[ith]+=done;
            return;
        }
        for (int64_t j=ith;j<count;j+=nth) {
            const int64_t r=j/top;
            auto router=static_cast<const unsigned char *>(ids->data)+r*ids->nb[1];
            int e=reinterpret_cast<const int32_t *>(router)[j%top];
            check(e>=0 && e<experts,"local route");
            auto row=static_cast<const unsigned char *>(x->data)+r*x->nb[2];
            evaluate(remote->bank[layer*experts+e],reinterpret_cast<const float *>(row),
                     static_cast<float *>(dst->data)+j*width);
            ++done;
        }
        remote->calls[ith]+=done;
        return;
    }
    for (int64_t i=0;i<x->ne[2];) {
        auto row=static_cast<const unsigned char *>(x->data)+i*x->nb[2];
        auto router=static_cast<const unsigned char *>(ids->data)+i*ids->nb[1];
        if (remote->grouped) {
            unsigned n=std::min<int64_t>(group_rows,x->ne[2]-i);
            remote->group(layer,n,row,x->nb[2],router,ids->nb[1],
                          static_cast<float *>(dst->data)+i*top*width);
            i+=n;
            continue;
        }
        remote->compute(layer,reinterpret_cast<const float *>(row),
                        reinterpret_cast<const int32_t *>(router),
                        static_cast<float *>(dst->data)+i*top*width);
        ++i;
    }
}

#ifdef BMLX_DAG
#include "async_ffn.hpp"
#endif

ggml_tensor *bmlx_dispatch(ggml_context *ctx,ggml_tensor *x,ggml_tensor *ids,int layer) {
    check(layer>=0 && layer<layers,"layer");
#ifdef BMLX_DAG
    if (bmlx_overlap()) return async_dispatch(ctx,x,ids,layer);
#endif
    ggml_tensor *args[]={x,ids};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,width,top,x->ne[2],1,args,2,dispatch,
                          remote->local ? GGML_N_TASKS_MAX : 1,
                          reinterpret_cast<void *>(uintptr_t(layer+1)));
}

struct Run {
    llama_model *model;
    const llama_vocab *vocab;
    int n;
    std::vector<int32_t> prompt;
    Run(llama_model *m): model(m),vocab(llama_model_get_vocab(m)),n(llama_vocab_n_tokens(vocab)) {
        const std::string text=std::getenv("BMLX_LONG") ? "Los primeros cien números primos son 2, 3, 5, 7, 11," : "The capital of Chile is";
        prompt.resize(64);
        int size=llama_tokenize(vocab,text.c_str(),text.size(),prompt.data(),64,false,false);
        check(size>0,"tokenize");
        prompt.resize(size);
        printf("PROMPT n=%d vocab=%d ids=",size,n);
        for (auto t:prompt) printf("%d,",t);
        puts("");
    }

    void generate(int rep, int steps, FILE *oracle) {
        auto cp=llama_context_default_params();
        cp.n_ctx=512;
        cp.n_batch=1;
        cp.n_ubatch=1;
        cp.n_threads=2;
        cp.n_threads_batch=2;
        auto *ctx=llama_init_from_model(model,cp);
        check(ctx,"context");
        auto *batch=llama_batch_ext_init(ctx);
        check(batch,"batch");
        if (remote) {remote->calls.fill(0);remote->barrier=0;}
        auto forward=[&](llama_token token,llama_pos pos) {
            auto before=remote?remote->sequence:0;
            llama_batch_ext_clear(batch);
            int idx=llama_batch_ext_add_token(batch,0,token);
            check(idx==0 && llama_batch_ext_set_pos(batch,idx,&pos) &&
                  llama_batch_ext_set_output_logits(batch,idx,true),"batch item");
            check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"decode");
            float *p=llama_get_logits_ith(ctx,-1);
            check(p,"logits");
            if (remote) check(remote->sequence-before==layers*top,"missing remote calls");
            return p;
        };
        auto greedy=[&](const float *p) {
            int best=0;
            for (int j=0;j<n;j++) {
                check(std::isfinite(p[j]),"nonfinite logits");
                if (p[j]>p[best]) best=j;
            }
            return best;
        };
        std::vector<float> ref(n);
        std::vector<int> ids;
        double begin=now();
        float *p=nullptr;
        int pos=0;
        for (auto t:prompt) p=forward(t,pos++);
        int tok=greedy(p);
        double prefill=now()-begin;
        double wait0=remote?remote->barrier:0;
        double dt=0;
        float delta=0;
        for (int i=0;i<=steps;i++) {
            if (oracle && !remote) {
                check(fwrite(p,sizeof(float),n,oracle)==size_t(n),"save reference");
            }
            if (oracle && remote) {
                check(fread(ref.data(),sizeof(float),n,oracle)==size_t(n),"reference length");
                int expected=greedy(ref.data());
                unsigned bad=0;
                for (int j=0;j<n;j++) {
                    float d=std::abs(ref[j]-p[j]);
                    delta=std::max(d,delta);
                    bad+=d>0.001f+0.01f*std::abs(ref[j]);
                }
                printf("CHECK %d got=%d ref=%d max_abs=%.8g bad=%u\n",i,tok,expected,delta,bad);
                check(expected==tok && !bad,"oracle mismatch");
            }
            if (rep<0) printf("REF pos=%d id=%d elapsed=%.4f\n",i,tok,now()-begin);
            check(!llama_vocab_is_eog(vocab,tok),"unexpected EOG");
            ids.push_back(tok);
            if (i==steps) break;
            double t=now();
            p=forward(tok,pos++);
            tok=greedy(p);
            dt+=now()-t;
        }
        printf("RUN rep=%d prefill_s=%.6f decode_n=%d decode_s=%.6f tps=%.6f wait_s=%.6f ids=",
               rep,prefill,steps,dt,steps/dt,remote?remote->barrier-wait0:0);
        for (int id:ids) printf("%d,",id);
        if (remote) {
            printf(" calls=");
            for (auto c:remote->calls) {check(c>0,"idle shard");printf("%u,",c);}
        }
        puts("");
        printf("OUTPUT ");
        for (int id:ids) {
            char buf[512];
            int len=llama_token_to_piece(vocab,id,buf,sizeof buf,0,false);
            check(len>=0,"token piece");
            fwrite(buf,1,len,stdout);
        }
        puts("");
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
};

#ifdef BMLX_DAG
#include "dag_runtime.hpp"
#endif
#include "suite.hpp"
#include "service.hpp"

#ifdef BMLX_GRAPH_ONLY
#include "graph_entry.hpp"
#else
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    check(!getenv("BMLX_FUSE") && !getenv("BMLX_FUSE_SERIAL"),"fusion requires resident graph");
    check(argc>=3,"usage: bmlx-q4 reference|distributed|suite ordered-gguf-shards...");
    const bool suite=std::string(argv[1])=="suite";
    const bool dist=suite || std::string(argv[1])=="distributed";
    check(dist || std::string(argv[1])=="reference","mode");
    llama_backend_init();
    Cluster cluster;
    auto t=now();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    auto *model=llama_model_load_from_file(argv[2],mp);
    check(model,"load model");
    printf("MODEL seconds=%.3f\n",now()-t);
    Run run(model);
    FILE *f=suite ? nullptr : fopen("reference.f32",dist?"rb":"wb");
    check(suite || f,"reference.f32");
    if (!dist) {
        run.generate(-1,8,f);
        check(!fclose(f),"flush oracle");
    } else {
        remote=&cluster;
        cluster.local=suite && std::getenv("BMLX_LOCAL") &&
                      std::string(std::getenv("BMLX_LOCAL"))=="1";
        if (suite && std::getenv("BMLX_SAMPLE")) {
            cluster.sample=fopen("frames.bin","wb");
            check(cluster.sample,"sample file");
        }
        if (suite && std::getenv("BMLX_MACROS")) {
            cluster.macros=fopen("macros.bin","wb");
            check(cluster.macros,"macro file");
        }
        cluster.configure();
        if (!cluster.local) cluster.connect_workers();
        if (cluster.manifest.empty()) cluster.distribute(argc-2,argv+2);
        else cluster.load_s3();
        if (cluster.macros) {
            check(!fclose(cluster.macros),"flush macros");
            cluster.macros=nullptr;
        }
        if (cluster.sample) {
            check(!fclose(cluster.sample),"flush frames");
            cluster.sample=nullptr;
        }
        if (suite) {
            if (auto *path=getenv("BMLX_SERVICE")) serve(model,cluster,path);
            else run_suite(model,cluster);
        } else {
            run.generate(0,8,f);
            check(fgetc(f)==EOF && !ferror(f),"extra reference data");
            fclose(f);
            const int steps=std::getenv("BMLX_LONG") ? 64 : 8;
            for (int i=1;i<=3;i++) run.generate(i,steps,nullptr);
        }
        cluster.stop();
    }
    llama_model_free(model);
    llama_backend_free();
    puts("COMPLETE");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"bmlx-q4: %s\n",e.what());
    return 2;
}
#endif
