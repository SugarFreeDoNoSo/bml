#pragma once
#include "greedy.hpp"
#include "long_cohort.hpp"
#include "coverage.hpp"
#include "replay.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <sys/resource.h>
#include <sstream>

// A closed cohort. Each lane has its own positions and recurrent/KV state.
// Prefill in chunks per lane, then one token per live lane in each graph.
namespace {
using Tokens=std::vector<llama_token>;
const std::array<std::string,5> prompts={
    "Los primeros cien números primos son 2, 3, 5, 7, 11,",
    "Capítulo primero. A las seis de la mañana, cuando el puerto de Valparaíso todavía estaba cubierto de niebla, Emilia abrió la carta y descubrió que",
    "En este capítulo explicaremos cómo se forma una estrella. El proceso comienza cuando una gran nube de gas y polvo",
    "Diario de viaje por la Patagonia chilena. Día uno. Al amanecer salimos de Puerto Natales con nuestras mochilas y",
    "La historia de las matemáticas está llena de preguntas sencillas que tardaron siglos en resolverse. Un ejemplo fascinante es"
};
const std::array<std::string,12> extra_prompts={
    "En la cima del cerro, el astrónomo anotó en su cuaderno las coordenadas de",
    "Para demostrar el teorema, partimos del caso más sencillo y luego",
    "Los pescadores de Chiloé conocen el viento y saben que al amanecer",
    "Antes de encender el primer computador del laboratorio, la profesora explicó",
    "En el mercado de Temuco, todos los domingos se reúnen",
    "El reloj de la vieja estación se había detenido a las siete. El jefe de trenes recordó",
    "El paso más delicado de la construcción del puente fue",
    "Una mañana de invierno en la biblioteca de Santiago encontré un mapa de",
    "Para estudiar la órbita de un planeta es necesario medir",
    "El primer día a bordo del buque de investigación, el equipo decidió",
    "Cuando la orquesta terminó el ensayo, la directora pidió a los músicos",
    "Para preparar una exposición sobre las lenguas de América, comenzaremos por"
};
const std::array<std::string,2> held_out={
    "Escribe en español el relato de una guardaparques que encuentra una carta al pie de un glaciar. La primera línea dice",
    "Responde con una sola oración en español y luego termina. ¿En qué continente está Chile? Respuesta:"
};
int select_token(llama_context *ctx,int row,int n,const llama_vocab *vocab,bool fixed,int &masked,
                 Replay &replay,int lane,int step) {
    auto local=[&] {
        const float *scores=llama_get_logits_ith(ctx,row);
        int choice=greedy_token(scores,n,fixed,masked,[&](int id){return llama_vocab_is_eog(vocab,id);});
        if (replay.enabled()) {
            char piece[512];
            int len=llama_token_to_piece(vocab,choice,piece,sizeof piece,0,false);
            check(len>=0 && len<=int(sizeof piece),"replay token text");
            replay.record(lane,step,row,choice,scores,piece,len);
        }
        return choice;
    };
#ifndef BMLX_SUITE_FIXTURE
    const auto start=observation.selection_begin();
#endif
#ifdef BMLX_DAG
    const int token=bmlx_dag::selected(n,local);
#else
    const int token=local();
#endif
#ifndef BMLX_SUITE_FIXTURE
    observation.selection_end(start,lane,step);
#endif
    return token;
}
void trial(llama_model *model,Cluster &c,int id,int first,int lanes,int steps,int chunk,int reuse,int threads,int grouped) {
    bool extended=false;
#if defined(BMLX_DAG) && !defined(BMLX_SUITE_FIXTURE)
    extended=c.local && first==1 && lanes==8 && getenv("BMLX_FUSION_PANEL") &&
             !getenv("BMLX_REPLAY") && !getenv("BMLX_HOLDOUT") && bmlx_dag::program.stage==3;
    if (c.local && fused::current().cap) fused::stats={};
#endif
    const auto cohort=scaling::active;
    if (cohort) {
        check(!id && first==cohort->first() && lanes==cohort->lanes &&
              steps==scaling::Cohort::rounds && threads==cohort->threads && c.local &&
              getenv("BMLX_FIXED") && !getenv("BMLX_REPLAY") && !getenv("BMLX_HOLDOUT"),
              "long trial shape");
        extended=true;
    }
    check((extended || (first>=0 && first<=4 && lanes>=1 && lanes<=4 && first+lanes<=5)) &&
          steps>=1 && (cohort || steps<=2048) && chunk>=1 && chunk<=32 && (reuse==0 || reuse==1) &&
          threads>=1 && threads<=16 && (!grouped || (grouped==1 && reuse)),"invalid case");
    const Output mode=output_policy();
    int first_layer=0,end_layer=layers;
#ifdef BMLX_DAG
    const auto &plan=bmlx_dag::program;
    if (plan.stage==1) end_layer=plan.cut;
    if (plan.stage==2) first_layer=plan.cut;
    check(plan.stage==3 || mode==Output::Full,"cropped output requires single stage");
#else
    check(mode==Output::Full,"cropped output requires DAG");
#endif
    check(mode==Output::Full || !std::getenv("BMLX_LAYER_DUMP"),"full residuals required");
    const bool fixed=std::getenv("BMLX_FIXED")!=nullptr;
    check(!c.local || threads<=nodes,"local worker limit");
#ifndef BMLX_SUITE_FIXTURE
    check(!c.packed || (grouped && !c.local),"Q8_K requires grouped remote evaluation");
    if (c.packed && id==0) puts("CODEC input=q8_k bytes=2336");
#endif
    c.grouped=grouped;
    printf("BEGIN id=%d first=%d lanes=%d steps=%d chunk=%d reuse=%d threads=%d grouped=%d fixed=%d\n",
           id,first,lanes,steps,chunk,reuse,threads,grouped,int(fixed));
    const auto *vocab=llama_model_get_vocab(model);
    int n=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params();
    int capacity=lanes;
    if (const auto *value=std::getenv("BMLX_CONTEXT_LANES")) {
        check(getenv("BMLX_REPLAY") && getenv("BMLX_REPLAY_DUMP") && c.local &&
              value[0]>='1' && value[0]<='4' && !value[1],"context capacity diagnostic only");
        capacity=value[0]-'0';
        check(capacity>=lanes,"context capacity below workload");
        printf("CONTEXT capacity=%d active=%d\n",capacity,lanes);
    }
    cp.n_seq_max=capacity;
    cp.n_ctx=capacity*((steps+128+511)/512*512);
    cp.n_batch=cp.n_ubatch=std::max(chunk,lanes);
    cp.n_threads=cp.n_threads_batch=threads;
#ifndef BMLX_SUITE_FIXTURE
#ifdef BMLX_DAG
    observation.configure(cp,id,first,lanes,bmlx_dag::program.stage,bmlx_dag::program.cut);
#else
    observation.configure(cp,id,first,lanes,3,0);
#endif
#endif
    auto *ctx=llama_init_from_model(model,cp);
    check(ctx,"suite context");
    auto *batch=llama_batch_ext_init(ctx);
    check(batch,"suite batch");
    c.calls.fill(0);
    c.barrier=0;
    c.avoided=0;
    c.reuse=reuse;
    if (getenv("BMLX_HOLDOUT")) printf("CORPUS id=%d name=held-out-v1\n",id);
    const bool rotate=getenv("BMLX_ROTATE"),neighbor=getenv("BMLX_OTHER_PREFIX");
    if (rotate || neighbor) {
        check(getenv("BMLX_REPLAY") && lanes==2 && first==1 && c.local && !(rotate && neighbor),
              "only one isolation variable");
        printf("ISOLATION rotation=%d neighbor_prefix=%d\n",int(rotate),neighbor?3:2);
    }
    int prefix=0;
    std::vector<int> masked(lanes);
    std::vector<Tokens> input(lanes),out(lanes);
    std::vector<int> pos(lanes);
    for (int s=0;s<lanes;s++) {
        const bool reserved=getenv("BMLX_HOLDOUT")!=nullptr;
        check(!reserved || (!neighbor && !rotate && first==1 && lanes==2),"held-out shape");
        const unsigned index=neighbor && s==1 ? 3 : first+s;
        const auto &p=reserved ? held_out.at(s) :
                      index<prompts.size() ? prompts[index] : extra_prompts.at(index-prompts.size());
        input[s].resize(128);
        int k=llama_tokenize(vocab,p.data(),p.size(),input[s].data(),128,false,false);
        check(k>0 && k<=128,"prompt length");
        input[s].resize(k);
        prefix+=k;
    }
    Replay replay;
    bool writer=true;
#ifdef BMLX_DAG
    writer=bmlx_dag::program.stage!=1;
#endif
    replay.start(first,steps,n,fixed,chunk,input,[&](int tok){return llama_vocab_is_eog(vocab,tok);},writer);
    if (replay.enabled()) {
        puts("REPLAY diagnostic=1");
#ifdef BMLX_DAG
        bmlx_dag::check_replay(replay.header());
#endif
    }
    int projected=0;
#ifndef BMLX_SUITE_FIXTURE
    c.cover=true;
    c.coverage={};
#else
    (void)first_layer; (void)end_layer;
#endif
    auto add=[&](int s,int tok,bool emit=true) {
        int i=llama_batch_ext_add_token(batch,(s+int(rotate))%lanes,tok);
        check(i>=0 && llama_batch_ext_set_pos(batch,i,&pos[s]) &&
              llama_batch_ext_set_output_logits(batch,i,emit),"token batch");
        ++pos[s];
    };
    auto process=[&](int rows,[[maybe_unused]] int prompt,[[maybe_unused]] int step) {
#ifndef BMLX_SUITE_FIXTURE
        int final_rows=step>0?rows:projections(mode,rows,step==0);
        c.coverage.declare(rows,final_rows,first_layer,end_layer);
        observation.start(prompt,step,rows,first);
#endif
        auto before=c.sequence;
        check(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"suite decode");
#ifndef BMLX_SUITE_FIXTURE
        c.coverage.finish();
        observation.finish(c.sequence,rows);
#endif
        int last=step>0?rows:projections(mode,rows,step==0);
        check(c.sequence-before==unsigned(((layers-1)*rows+last)*top),"incomplete batch");
    };
    double start=now();
    for (int s=0;s<lanes;s++) {
        int len=int(input[s].size());
        for (int i=0;i<len;i+=chunk) {
            llama_batch_ext_clear(batch);
            int count=std::min(chunk,len-i);
            const int outputs=projections(mode,count,i+count==len);
            projected+=outputs;
            for (int j=0;j<count;j++) add(s,input[s][i+j],j>=count-outputs);
            process(count,first+s,i+count==len?0:-1);
            if (i+count==len)
                out[s].push_back(select_token(ctx,count-1,n,vocab,fixed,masked[s],replay,s,0));
        }
    }
    const double prefill=now()-start,wait=c.barrier;
#if defined(BMLX_DAG) && !defined(BMLX_SUITE_FIXTURE)
    if (c.local && fused::current().cap) fused::begin_decode();
#endif
    const uint64_t saved=c.avoided, requests=c.requests;
    rusage a{},b{};
    getrusage(RUSAGE_SELF,&a);
    int decoded=0, rounds=0,full=0;
    std::vector<int> active;
    std::vector<double> latency;
    active.reserve(lanes);
    latency.reserve(steps);
    if (cohort) cohort->align();
    const double begin=now();
    if (cohort) printf("ORIGIN %.9f\n",begin);
    std::array<double,32> times{};
    double block_start=begin;
    int block_tokens=0;
    for (int i=0;i<steps;i++) {
        double mark=now();
        llama_batch_ext_clear(batch);
        active.clear();
        for (int s=0;s<lanes;s++) {
            auto tok=replay.next(s,i,out[s].back());
            if (!llama_vocab_is_eog(vocab,tok)) {
                active.push_back(s);
                add(s,tok);
            }
        }
        if (active.empty()) break;
        process(int(active.size()),-1,i+1);
        for (int r=0;r<int(active.size());r++) {
            int s=active[r];
            out[s].push_back(select_token(ctx,r,n,vocab,fixed,masked[s],replay,s,i+1));
        }
        decoded+=int(active.size());
        ++rounds;
        full+=int(active.size())==lanes;
        const double done=now();
        latency.push_back(done-mark);
        if (cohort) {
            times[i%32]=done-begin;
            if (rounds%32==0) {
                printf("LAP %d",rounds);
                for (double t:times) printf(" %.9f",t);
                puts("");
            }
        }
        if (!replay.enabled() && rounds%256==0) {
            double t=now();
            printf("WINDOW id=%d step=%d tokens=%d seconds=%.6f\n",
                   id,rounds,decoded-block_tokens,t-block_start);
            block_start=t;
            block_tokens=decoded;
        }
    }
    double elapsed=now()-begin;
    getrusage(RUSAGE_SELF,&b);
#if defined(BMLX_DAG) && !defined(BMLX_SUITE_FIXTURE)
    if (c.local && fused::current().cap) {
        fused::report("prefill",fused::prefill);
        fused::report("decode",fused::stats);
    }
#endif
    check(decoded>0 && full>0,"empty decode");
#ifdef BMLX_DAG
    if (fixed) bmlx_dag::sync_masked(masked,steps);
#endif
    if (replay.enabled()) {
        check(decoded==steps*lanes && full==steps,"short replay");
        replay.finish();
        llama_batch_ext_free(batch);
        llama_free(ctx);
        return;
    }
#ifndef BMLX_SUITE_FIXTURE
    if (mode!=Output::Full) {
        printf("COVER id=%d output=%s projected=%d rows=",id,
               mode==Output::Auxiliary?"auxiliary":"selective",projected);
        for (int k:c.coverage.observed) printf("%d,",k);
        puts("");
    }
#endif
    std::sort(latency.begin(),latency.end());
    auto cpu=[](rusage u) {return u.ru_utime.tv_sec+u.ru_stime.tv_sec+
        1e-6*(u.ru_utime.tv_usec+u.ru_stime.tv_usec);};
    printf("MEASURE id=%d prompt=%d prefill_s=%.6f decode_n=%d rounds=%d full=%d decode_s=%.6f "
           "p50_s=%.6f p95_s=%.6f moe_s=%.6f cpu_s=%.6f major=%ld rss_kib=%ld avoided=%llu requests=%llu calls=",
           id,prefix,prefill,decoded,rounds,full,elapsed,latency[(rounds-1)/2],
           latency[(95*rounds-1)/100],c.barrier-wait,cpu(b)-cpu(a),b.ru_majflt-a.ru_majflt,
           b.ru_maxrss,(unsigned long long)(c.avoided-saved),(unsigned long long)(c.requests-requests));
    const int workers=c.local?threads:nodes;
    check(std::accumulate(c.calls.begin(),c.calls.end(),uint64_t{0})==
          uint64_t((prefix+decoded)*layers-prefix+projected)*top,"evaluation count");
    for (int i=0;i<workers;++i) printf("%u,",c.calls[i]);
    puts("");
    for (int s=0;s<lanes;s++) {
        printf("LANE id=%d prompt_id=%d input=%zu masked=%d eog=%d ids=",id,first+s,input[s].size(),masked[s],
               int(llama_vocab_is_eog(vocab,out[s].back())));
        for (int tok:out[s]) printf("%d,",tok);
        puts("");
        if (cohort) continue; // Per-worker logs own the IDs. No shared text files.
        std::string file="text-"+std::to_string(id)+"-"+std::to_string(first+s)+".txt";
        auto *f=fopen(file.c_str(),"wb");
        check(f,"text file");
        for (int tok:out[s]) {
            char piece[512];
            int len=llama_token_to_piece(vocab,tok,piece,sizeof piece,0,false);
            check(len>=0 && fwrite(piece,1,len,f)==size_t(len),"token text");
        }
        check(!fclose(f),"flush text");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
}
void run_suite(llama_model *model,Cluster &c) {
    printf("KERNEL select=%s share_input=%d\n",selector().name,int(std::getenv("BMLX_SHARE_INPUT")!=nullptr));
    const char *cases=std::getenv("BMLX_CASES");
    if (std::getenv("BMLX_REPLAY") || std::getenv("BMLX_REPLAY_DUMP"))
        check(cases && !std::strchr(cases,';'),"one explicit case per replay");
    std::istringstream in(cases ? cases :
        "0 1 8 1 0 2;0 1 64 1 0 2;0 1 64 1 1 2;0 1 64 8 1 2;"
        "1 1 256 8 1 2;1 2 256 8 1 2;1 4 128 8 1 2");
    std::string line;
    int id=0;
    while (std::getline(in,line,';')) {
        std::istringstream row(line);
        int first,lanes,steps,chunk,reuse,threads;
        int grouped=0;
        std::string extra;
        check(id<32 && (row>>first>>lanes>>steps>>chunk>>reuse>>threads),"bad BMLX_CASES");
        row>>std::ws;
        if (!row.eof()) check((row>>grouped) && !(row>>extra),"bad group option");
#ifndef BMLX_SUITE_FIXTURE
        if (auto *path=getenv("BMLX_DISPATCH_PROFILE")) {
            check(!id && !c.local && grouped,"profile requires one remote grouped warm-up");
#ifdef BMLX_DAG
            check(bmlx_dag::program.stage==3,"dispatch profile needs single stage");
#endif
            c.timeline=fopen(path,"wx");
            check(c.timeline,"dispatch profile");
            unsetenv("BMLX_DISPATCH_PROFILE");
        }
#endif
        trial(model,c,id++,first,lanes,steps,chunk,reuse,threads,grouped);
#ifndef BMLX_SUITE_FIXTURE
        c.finish_timeline();
        if (id==1 && getenv("BMLX_PROFILE_ONCE")) {
            observation.close();
            unsetenv("BMLX_PROFILE");
        }
#endif
    }
    check(id>0,"no cases");
#ifndef BMLX_SUITE_FIXTURE
    observation.close();
#endif
}
} // namespace
