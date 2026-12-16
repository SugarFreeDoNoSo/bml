#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include "llama-model.h"
#include "l1.hpp"
#include "dense_l1.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <numeric>

using namespace bmlx;
static std::vector<Expert> bank;
static l1::Policy policy;
static dense::l1::Policy dense_policy;
static bool custom=false, qwen=false;
struct alignas(64) Counter { uint64_t n=0; };
static std::array<Counter,nodes> calls{};
bool bmlx_enabled(){return qwen && custom;}
bool use_dense_bmlx(){return !qwen && custom;}
#include "dispatch.inc"

// Same GGUF layout as cluster.hpp. Reuse llama's read-only views on Windows.
static void map_experts(const llama_model *model){
    check(model->hparams.n_layer()==layers,"layer count");
    bank.resize(layers*experts);
    uint64_t bytes=0, q4=0;
    for(int l=0;l<layers;l++){
        const auto &layer=model->layers.at(l);
        auto *f=layer.ffn_gate_up_exps;
        const ggml_tensor *w[]={f?f:layer.ffn_gate_exps,f?f:layer.ffn_up_exps,layer.ffn_down_exps};
        for(unsigned k=0;k<3;k++){
            auto *t=w[k];
            const int factor=(f && k!=Down)?2:1;
            check(t && t->data && ggml_is_contiguous(t) && supported(t->type) &&
                  t->ne[0]==ncols(k) && t->ne[1]==factor*nrows(k) &&
                  t->ne[2]==experts && t->ne[3]==1,"mapped layout");
            size_t size=ggml_row_size(t->type,ncols(k))*nrows(k);
            check(size*experts*factor==ggml_nbytes(t),"mapped extent");
            for(int e=0;e<experts;e++){
                auto &m=bank[l*experts+e][k];
                m.type=t->type; m.rows=nrows(k);
                m.mapped=(const unsigned char *)t->data+(e*factor+(k==Up && f))*size;
                bytes+=size;
                q4+=(m.type==GGML_TYPE_Q4_K);
            }
        }
    }
    fprintf(stderr,"Mapped BMLX bank %llu bytes, %llu Q4_K matrices\n",bytes,q4);
}

// Experimental dense mapping: 3 independent Q2_0 matrix projections per layer.
// GGML runs activation, attention and normalization with the original graph.
static void dense_op(ggml_tensor *dst,int ith,int nth,void*){
    auto *w=dst->src[0], *x=dst->src[1];
    check(nth<=nodes && w->data && w->type==GGML_TYPE_Q2_0 && ggml_is_contiguous(w) &&
          x->type==GGML_TYPE_F32 && x->nb[0]==4 && x->ne[0]==w->ne[0] &&
          x->ne[2]==1 && x->ne[3]==1 && ggml_is_contiguous(dst),"dense layout");
    const int cols=w->ne[0], rows=w->ne[1];
    const int lo=rows*ith/nth, hi=rows*(ith+1)/nth;
    dense::Matrix m;
    m.type=w->type; m.rows=hi-lo;
    m.mapped=(const unsigned char*)w->data+lo*w->nb[1];
    const int span=dense_policy.pair?2:1;
    for(int r=0;r<x->ne[1];r+=span){
        int count=std::min<int>(span,x->ne[1]-r);
        const float *in[2]; float *out[2];
        for(int j=0;j<count;j++){
            in[j]=(const float*)((const unsigned char*)x->data+(r+j)*x->nb[1]);
            out[j]=(float*)dst->data+(r+j)*rows+lo;
        }
        if(dense_policy.bytes){
            dense::Prepared inputs[2];
            auto &stat=dense::l1::stats[ith];
            dense::l1::project(dense_policy,m,cols,inputs,in,out,count,stat);
            if(!ith) stat.paired+=(count==2);
        }else m.multiply(cols,in[0],out[0]);
        calls[ith].n+=count*m.rows;
    }
}
ggml_tensor *dense_project(ggml_context *ctx,ggml_tensor *w,ggml_tensor *x){
    check(w->type==GGML_TYPE_Q2_0 && w->ne[2]==1 && w->ne[3]==1,"expected Q2_0 dense weights");
    ggml_tensor *args[]={w,x};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],1,1,args,2,dense_op,GGML_N_TASKS_MAX,nullptr);
}

static PROCESS_MEMORY_COUNTERS memory(){
    PROCESS_MEMORY_COUNTERS m{};
    check(GetProcessMemoryInfo(GetCurrentProcess(),&m,sizeof(m)),"memory metrics");
    return m;
}
static unsigned long long available(){
    MEMORYSTATUSEX ms{};ms.dwLength=sizeof(ms);check(GlobalMemoryStatusEx(&ms),"RAM");return ms.ullAvailPhys;
}
static void reset_counts(){calls={};l1::stats={};dense::l1::stats={};}
static void trial(llama_model *model,int threads,int lanes,int steps,int rep,std::string variant){
    custom=variant!="stock"; policy={}; dense_policy={};
    if(custom && variant!="base"){
        auto k=variant.find('-'); check(k!=std::string::npos,"mode");
        auto kib=variant.substr(0,k); auto kernel=variant.substr(k+1);
        if(qwen)policy=l1::configure(kib.c_str(),kernel.c_str(),"1");
        else {
            check(kernel=="ggml","Bonsai uses Q2_0");
            dense_policy=dense::l1::configure(kib.c_str(),"ggml","1");
        }
    }
    auto cp=llama_context_default_params();
    cp.n_seq_max=lanes;cp.n_ctx=512*lanes;cp.n_batch=cp.n_ubatch=32;
    cp.n_threads=cp.n_threads_batch=threads;
    auto *ctx=llama_init_from_model(model,cp);check(ctx,"context");
    auto *batch=llama_batch_ext_init(ctx);check(batch,"batch");
    auto *vocab=llama_model_get_vocab(model);
    const int n=llama_vocab_n_tokens(vocab);
    const std::string prompts[]={"La capital de Chile es","Los primeros números primos son 2, 3, 5, 7,"};
    std::vector<std::vector<int>> ids(lanes);
    llama_pos pos[2]={};
    auto add=[&](int s,int tok){
        int i=llama_batch_ext_add_token(batch,s,tok);
        check(i>=0 && llama_batch_ext_set_pos(batch,i,&pos[s]) &&
              llama_batch_ext_set_output_logits(batch,i,true),"batch item");
        ++pos[s];
    };
    auto forward=[&](){
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"decode");
    };
    int masked=0;
    auto choose=[&](int s,int row){
        const float *p=llama_get_logits_ith(ctx,row);check(p,"logits");
        int best=0;
        for(int i=0;i<n;i++){
            check(std::isfinite(p[i]),"nonfinite logit");
            if(p[i]>p[best])best=i;
        }
        if(llama_vocab_is_eog(vocab,best)){
            ++masked;best=-1;
            for(int i=0;i<n;i++)if((best<0 || p[i]>p[best])&&!llama_vocab_is_eog(vocab,i))best=i;
        }
        check(best>=0,"token");ids[s].push_back(best);
    };
    reset_counts();
    std::vector<double> times;times.reserve(steps);
    double begin=now();
    for(int s=0;s<lanes;s++){
        int tok[32];
        int len=llama_tokenize(vocab,prompts[s].data(),prompts[s].size(),tok,32,false,false);
        check(len>0 && len<=32,"prompt");
        llama_batch_ext_clear(batch);
        for(int i=0;i<len;i++)add(s,tok[i]);
        forward(); choose(s,len-1);
    }
    double prefill=now()-begin;
    reset_counts();
    auto start=memory();auto avail=available();
    double decode=now();
    for(int step=0;step<steps;step++){
        double t=now();
        llama_batch_ext_clear(batch);
        for(int s=0;s<lanes;s++)add(s,ids[s].back());
        forward();
        for(int s=0;s<lanes;s++)choose(s,s);
        times.push_back(1000*(now()-t));
    }
    double dt=now()-decode;
    auto end=memory();
    uint64_t done=0,pairs=0,simd=0,dots=0;
    for(int t=0;t<nodes;t++){
        done+=calls[t].n;
        pairs+=qwen?l1::stats[t].paired:dense::l1::stats[t].paired;
        simd+=l1::stats[t].simd_rows;
        dots+=l1::stats[t].ggml_rows+dense::l1::stats[t].ggml_rows;
    }
    uint64_t expected=uint64_t(lanes)*steps*model->hparams.n_layer()*(qwen?top:2*17408+5120);
    check(done==(custom?expected:0),"projection coverage");
    if(policy.bytes || dense_policy.bytes)check(simd+dots==expected*(qwen?width+2*hidden:1),"dot count");
    if(policy.kernel)check(simd>0,"no SIMD");
    std::sort(times.begin(),times.end());
    std::cout<<std::setprecision(9)<<"{\"model\":\""<<(qwen?"Qwen4":"Bonsai")<<"\",\"variant\":\""<<variant
        <<"\",\"rep\":"<<rep<<",\"threads\":"<<threads<<",\"lanes\":"<<lanes<<",\"steps\":"<<steps
        <<",\"prefill_s\":"<<prefill<<",\"decode_s\":"<<dt<<",\"tps\":"<<steps*lanes/dt
        <<",\"p95_ms\":"<<times.at((95*steps+99)/100-1)<<",\"calls\":"<<done<<",\"pairs\":"<<pairs
        <<",\"avx2_rows\":"<<simd<<",\"ggml_rows\":"<<dots<<",\"peak_ws\":"<<end.PeakWorkingSetSize
        <<",\"ws\":"<<end.WorkingSetSize<<",\"available\":"<<std::min(avail,available())
        <<",\"faults\":"<<end.PageFaultCount-start.PageFaultCount<<",\"masked\":"<<masked<<",\"ids\":[";
    for(int s=0;s<lanes;s++){
        if(s)std::cout<<",";
        std::cout<<"[";
        for(size_t j=0;j<ids[s].size();j++)std::cout<<(j?",":"")<<ids[s][j];
        std::cout<<"]";
        fprintf(stderr,"\n%s -> ",prompts[s].c_str());
        for(auto id:ids[s]){
            char buf[1024];int len=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,false);
            check(len>=0,"piece");fwrite(buf,1,len,stderr);
        }
        fprintf(stderr,"\n");
    }
    std::cout<<"]}"<<std::endl;
    llama_batch_ext_free(batch);llama_free(ctx);
}
int main(int argc,char **argv)try{
    check(argc>=7,"bench FILE THREADS LANES STEPS REPETITIONS MODE...");
    int threads=std::stoi(argv[2]),lanes=std::stoi(argv[3]),steps=std::stoi(argv[4]),reps=std::stoi(argv[5]);
    check(threads>0 && threads<=nodes && (lanes==1||lanes==2) && steps>=1 && steps<=448 && reps>=1,"range");
    check(!getenv("BMLX_SHARE_INPUT"),"unset BMLX_SHARE_INPUT");
    if(threads==4)check(SetProcessAffinityMask(GetCurrentProcess(),15),"P-core affinity");
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    auto *model=llama_model_load_from_file(argv[1],mp);check(model,"model");
    qwen=model->arch==LLM_ARCH_QWEN4EXP;
    check(qwen || model->arch==LLM_ARCH_QWEN35,"architecture");
    if(qwen)map_experts(model);
    std::vector<std::string> modes(argv+6,argv+argc);
    trial(model,threads,lanes,steps,0,modes.front());
    for(int rep=1;rep<=reps;rep++){
        if(rep%2==0)std::reverse(modes.begin(),modes.end());
        for(auto &mode:modes)trial(model,threads,lanes,steps,rep,mode);
        if(rep%2==0)std::reverse(modes.begin(),modes.end());
        if(rep%2==0 && modes.size()>2)std::rotate(modes.begin(),modes.begin()+1,modes.end());
    }
    llama_model_free(model);llama_backend_free();
}catch(const std::exception &e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
