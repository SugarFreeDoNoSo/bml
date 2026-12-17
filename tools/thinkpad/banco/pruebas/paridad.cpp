// Real Qwen4 oracle. This is a test binary only. It deliberately opens both
// the GGUF reference matrices and the independent persisted bank simultaneously.
#include "bmlx_local.hpp"
#include "evaluate.hpp"
#include <iostream>

int main()try {
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX);
    const auto ws=tune_worker();
    llama_log_set([](ggml_log_level l,const char *s,void*) {
        if(l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);
    },nullptr);
    llama_backend_init();
    const auto start=now();
    llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        llama_model_load_from_file("model/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",mp),llama_model_free);
    check(bind_experts(model.get())==ssd::payload,"reference weights");
    ssd::reader=std::make_unique<ssd::Reader>();
    auto &reader=*ssd::reader;
    alignas(64) float in[2][width],original[2][width],output[2][width];
    const float *x[]={in[0],in[1]};
    float *a[]={original[0],original[1]},*b[]={output[0],output[1]};
    uint32_t seed=0xa53fe14c;
    l1::Stats reference{};
    uint64_t bytes=0,values=0;
    for(unsigned k=0;k<ssd::total;++k){
        auto *p=reader.get(k);
        check(p,"CRC/record header");
        for(const auto &f:reader.plan.schedule){
            check(!std::memcmp(bank[k][f.kind].mapped+f.row*f.stride,p+f.data,f.rows*f.stride),
                  "raw Q4_K mismatch");
            bytes+=f.rows*f.stride;
        }
        for(auto &row:in)for(float &z:row){
            seed=1664525*seed+1013904223;
            z=float(int(seed>>16)-32768)/32768.0f;
        }
        // Exercise both cases for every expert, with all outputs overwritten.
        for(unsigned count:{1u,2u}){
            std::memset(output,0xff,sizeof output);
            l1::evaluate_rows(policy,bank[k],x,a,count,reference);
            ssd::evaluate_stored(policy,k,x,b,count,0);
            ssd::healthy();
            check(!std::memcmp(original,output,count*sizeof original[0]),"AVX2 output mismatch");
            values+=uint64_t(count)*width;
        }
        if(k%1024==1023)std::cout<<"checked="<<k+1<<" seconds="<<now()-start<<std::endl;
    }
    auto &actual=l1::stats[0];
    ssd::verify_coverage(0,actual);
    check(bytes==ssd::payload && reader.seen==ssd::total && actual.evaluations==3*ssd::total &&
          actual.paired==ssd::total && actual.simd_rows==reference.simd_rows,"coverage");
    // Negative controls only touch a private copy. The bank stays read-only.
    std::vector<ssd::Byte> copy(reader.get(0),reader.get(0)+ssd::expert_bytes);
    copy[ssd::head+1]^=1;
    check(ssd::crc_expert(copy.data())!=reader.plan.address[0].crc,"CRC failed to detect a flipped bit");
    copy[0]^=1;
    check(!ssd::match_headers(reader.plan,copy.data(),0),"undetected header modification");
    ++reader.plan.address[0].offset;
    bool rejected=false;
    try{ssd::validate_plan(reader.plan);}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"bad offset accepted");
    --reader.plan.address[0].offset;
    reader.checked[0].store(false);
    reader.plan.address[0].crc^=1;
    check(reader.get(0)==nullptr && reader.bad.load(),"corruption did not fail closed");
    std::cout<<"PASS manifest="<<reader.identity<<" experts="<<ssd::total
             <<" bytes="<<bytes<<" outputs="<<values<<" rows="<<actual.simd_rows
             <<" mismatches=0 negative=4 ws_limit="<<ws<<" seconds="<<now()-start<<std::endl;
    model.reset();
    llama_backend_free();
    return 0;
}catch(const std::exception &err){std::cerr<<"ERROR "<<err.what()<<std::endl;return 1;}
