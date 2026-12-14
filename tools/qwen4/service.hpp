#pragma once
#include "admission.hpp"
#include <fstream>
#include <map>

// This file is included after suite.hpp to use the same prompts and selector.
// One experiment is scoped to one loaded model, tokenizer and output policy.
namespace {
void serve_one(llama_model *model,Cluster &c,const char *path,int index) {
    check(!std::getenv("BMLX_REPLAY") && !std::getenv("BMLX_REPLAY_DUMP") &&
          !std::getenv("BMLX_LAYER_DUMP") && !std::getenv("BMLX_PROFILE") &&
          output_policy()==Output::Full,"incompatible service mode");
#ifdef BMLX_DAG
    check(bmlx_dag::program.stage==3,"single-stage service only");
#endif
    std::ifstream src(path);
    int lanes,queue,wait,chunk,threads,cache_mib;
    check((src>>lanes>>queue>>wait>>chunk>>threads>>cache_mib) &&
          (chunk==4 || chunk==8 || chunk==16 || chunk==32) && threads>=1 && threads<=nodes &&
          cache_mib>=0 && cache_mib<=1024,"service header");
    Admission a(lanes,queue,wait);
    while (src>>std::ws && !src.eof()) {
        int arrival,prompt,limit,cancel;
        std::string scope;
        check(bool(src>>arrival>>prompt>>limit>>cancel>>scope),"request fields");
        a.add(arrival,prompt,limit,cancel,scope);
    }
    check(src.eof() && !a.jobs.empty(),"service trace");
    const auto *vocab=llama_model_get_vocab(model);
    const int n=llama_vocab_n_tokens(vocab);
    const bool fixed=std::getenv("BMLX_FIXED")!=nullptr;
    int maxlen=0;
    for (auto &q:a.jobs) {
        const auto &text=prompts[q.prompt];
        q.input.resize(128);
        int len=llama_tokenize(vocab,text.data(),text.size(),q.input.data(),128,false,false);
        check(len>0 && len<=128,"prompt");
        q.input.resize(len);
        maxlen=std::max(maxlen,len+q.limit);
    }
    auto cp=llama_context_default_params();
    cp.n_seq_max=lanes;
    cp.n_ctx=lanes*((maxlen+511)/512*512);
    cp.n_batch=cp.n_ubatch=std::max(lanes,chunk);
    cp.n_threads=cp.n_threads_batch=threads;
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"service context");
    auto *batch=llama_batch_ext_init(ctx);
    check(batch,"service batch");
    c.reuse=c.grouped=c.cover=true;
    c.coverage={};
    Replay off;
    auto clear=[&](int lane){
        check(llama_memory_seq_rm(llama_get_memory(ctx),lane,0,-1),"sequence retirement");
    };
    auto add=[&](Request &q,int tok) {
        int i=llama_batch_ext_add_token(batch,q.lane,tok);
        check(i>=0 && llama_batch_ext_set_pos(batch,i,&q.position) &&
              llama_batch_ext_set_output_logits(batch,i,true),"service input");
        ++q.position;
    };
    auto process=[&](int rows) {
        c.coverage.declare(rows,rows);
        auto seq=c.sequence;
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"service graph");
        c.coverage.finish();
        check(c.sequence-seq==unsigned(320*rows),"service coverage");
    };
    struct Snapshot {std::vector<uint8_t> bytes; int token;};
    using Key=std::pair<std::string,std::vector<int>>;
    std::map<Key,Snapshot> cache;
    size_t used=0,hits=0,evictions=0;
    const size_t budget=size_t(cache_mib)<<20;
    double start=now();
    auto emit=[&](Ticket t,int tok) {
        auto &q=a.resolve(t);
        q.output.push_back(tok);
        q.times.push_back(now()-start);
        if (llama_vocab_is_eog(vocab,tok)) a.finish(t,"eog",clear);
        else if (int(q.output.size())==q.limit) a.finish(t,"limit",clear);
    };
    for (int round=0;!a.done();++round) {
        a.admit(round,now()-start,clear);
        std::vector<Ticket> active;
        for (int i=0;i<lanes;i++) if (a.owners[i]>=0) {
            auto t=a.ticket(i);
            auto &q=a.resolve(t);
            if (!q.output.empty()) active.push_back(t);
        }
        // Give existing continuations one step before spending the next
        // prefill budget. Never mix distinct prompt lengths in one ubatch.
        if (!active.empty()) {
            llama_batch_ext_clear(batch);
            for (auto t:active) {
                auto &q=a.resolve(t);
                add(q,q.output.back());
            }
            process(int(active.size()));
            for (int r=0;r<int(active.size());r++) {
                auto &q=a.resolve(active[r]);
                emit(active[r],select_token(ctx,r,n,vocab,fixed,q.masked,off,q.lane,int(q.output.size())));
            }
        }
        for (int j=0;j<lanes;++j) {
            const int lane=(j+round)%lanes;
            if (a.owners[lane]<0) continue;
            auto t=a.ticket(lane);
            auto &q=a.resolve(t);
            if (!q.output.empty()) continue;
            const Key key{q.scope,q.input};
            if (budget && !q.position && cache.count(key)) {
                const auto &snapshot=cache.at(key);
                const auto &bytes=snapshot.bytes;
                check(llama_state_seq_set_data(ctx,bytes.data(),bytes.size(),lane)==bytes.size(),
                      "incomplete prefix restore");
                q.position=int(q.input.size());
                ++hits;
                emit(t,snapshot.token);
                break;
            }
            int rows=std::min(chunk,int(q.input.size())-q.position);
            llama_batch_ext_clear(batch);
            for (int k=0;k<rows;k++) add(q,q.input.at(q.position));
            process(rows);
            if (q.position==int(q.input.size())) {
                int tok=select_token(ctx,rows-1,n,vocab,fixed,q.masked,off,lane,0);
                if (budget && !cache.count(key)) {
                    size_t bytes=llama_state_seq_get_size(ctx,lane);
                    if (bytes && bytes<=budget) {
                        while (used+bytes>budget) {
                            used-=cache.begin()->second.bytes.size();
                            cache.erase(cache.begin());
                            ++evictions;
                        }
                        Snapshot snapshot{std::vector<uint8_t>(bytes),tok};
                        check(llama_state_seq_get_data(ctx,snapshot.bytes.data(),bytes,lane)==bytes,
                              "incomplete prefix snapshot");
                        cache.emplace(key,std::move(snapshot));
                        used+=bytes;
                    }
                }
                emit(t,tok);
            }
            break;
        }
    }
    const auto wall=now()-start;
    printf("SERVICE trial=%d slots=%d chunk=%d threads=%d budget=%d requests=%zu seconds=%.9f hits=%zu cache_bytes=%zu evictions=%zu\n",
           index,lanes,chunk,threads,cache_mib,a.jobs.size(),wall,hits,used,evictions);
    for (const auto &q:a.jobs) {
        printf("RESPONSE id=%d prompt=%d slot=%d generation=%d result=%s limit=%d arrival=%.9f admit=%.9f ids=",
               q.id,q.prompt,q.lane,q.generation,q.terminal.c_str(),q.limit,q.arrived,q.admitted);
        for (auto id:q.output) printf("%d,",id);
        printf(" times=");
        for (auto instant:q.times) printf("%.9f,",instant);
        puts("");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
}

void serve(llama_model *model,Cluster &c,const char *path) {
    if (*path!='@') {
        serve_one(model,c,path,0);
        return;
    }
    std::ifstream files(path+1);
    std::string job;
    int index=0;
    while (files>>job) {
        check(index<64 && job[0]=='/',"service series path");
        serve_one(model,c,job.c_str(),index++);
    }
    check(!files.bad() && files.eof() && index,"service series");
}
}
