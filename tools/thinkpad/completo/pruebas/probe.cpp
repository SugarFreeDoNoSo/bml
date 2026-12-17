#define BMLX_TRACE
#include "network.hpp"
#include <iostream>
using namespace q4;
int wmain(int argc,wchar_t **argv)try{
    SetConsoleOutputCP(CP_UTF8);
    check(argc>=3,"probe <model> <text> [max] [batch] [trace]");
    tune();auto m=std::make_unique<Model>(fs::path(argv[1]));Network net(*m);Tokenizer tokenizer{m->vocab};
    U omitted=0;
    auto ids=tokenizer.prompt({narrow(argv[2])},128,2048,omitted);
    U maximum=argc>3?_wtoi(argv[3]):32,chunk=argc>4?_wtoi(argv[4]):32;
    check(maximum && maximum<=512 && chunk && chunk<=32,"limits");
    std::ofstream dump;
    if(argc>5){
        dump.open(fs::path(argv[5]),std::ios::binary);
        net.trace=[&](U,const char *,const float *x,U n){dump.write((const char*)x,n*sizeof(float));};
    }
    auto start=now();
    for(U i=0;i<ids.size();i+=chunk){
        U n=std::min<U>(chunk,U(ids.size())-i);
        net.forward(ids.data()+i,n,i+n==ids.size());
        net.trace=nullptr;
        printf("PREFILL %u/%zu s=%.3f experts=%u seen=%u mem=%.2f\n",i+n,ids.size(),now()-start,
             U(net.stats.experts),U(m->expertsSeen),working()/double(GiB));fflush(stdout);
    }
    string answer;U generated=0;double first=0,last=0;
    for(U j=0;j<maximum;++j){
        auto id=net.greedy();
        if(j==0)first=now();
        if(dump)dump.write((const char*)net.logits.data(),net.logits.size()*sizeof(float));
        printf("%u(%.3f) ",id,net.logits[id]);fflush(stdout);
        if(id>=Ordinary)break;
        last=j==0?first:now();
        answer+=m->vocab.piece(id);++generated;
        if(j+1<maximum)net.forward(&id,1);
    }
    printf("\nANSWER %s\n",answer.c_str());
    printf("DONE tokens=%u ttft=%.3f total=%.3f rate=%.3f experts=%llu seen=%u pairs=%llu\n",
           generated,first-start,now()-start,last>first?(generated-1)/(last-first):0,
           (unsigned long long)net.stats.experts,U(m->expertsSeen),(unsigned long long)net.stats.pairs);
    return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR: %s\n",e.what());return 1;}
