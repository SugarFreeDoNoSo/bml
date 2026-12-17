// Offline source-vs-package verification. Only this test and bmlx-pack can
// see the source layout. The inference binary cannot load source tensors.
#include "math.hpp"
#include "source.hpp"
#include "tokenizer.hpp"
using namespace q4;

int wmain(int argc,wchar_t **argv)try{
    check(argc==3,"verify <input> <bmlx>");
    tune();
    const auto start=now();
    auto m=std::make_unique<Model>(fs::path(argv[2]));
    printf("INDEX %s files=%u bytes=%llu ms=%.2f\n",hex(m->identity).c_str(),m->fileCount(),
           (unsigned long long)m->fileBytes,m->openMs);
    const Lexicon &lex=m->vocab;
    for(U i=0;i<Ordinary;++i)check(lex.find(lex.piece(i))==i,"BPE lookup");
    U pairs=0;
    for(auto &p:lex.dict->pair)if(p.priority){
        check(lex.merge(p.left,p.right)==&p && string(lex.piece(p.left))+string(lex.piece(p.right))==lex.piece(p.out),
              "BPE merge");
        ++pairs;
    }
    Tokenizer t{lex};U omitted=0;
    auto ids=t.prompt({"Escribe una lista numerada de 60 animales distintos, uno por línea."},48,2048,omitted);
    for(auto id:ids)printf("%u ",id);
    printf("\nLANGUAGE tokens=%u pairs=%u\n",Words,pairs);fflush(stdout);
    check(ids==Tokens{248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,
        248045,8678,198,1026,72494,644,67522,384,18905,5664,374,5114,1998,327,11,184245,
        1649,979,14385,276,36832,196898,13,248046,198,248045,846,198,36,6076,4931,13719,
        7609,2499,401,220,21,15,181483,178275,11,23148,4018,53308,13,248046,198,248045,
        74455,198,248068,248069},"Tokenización diferente al control.");
    Math math(*m);
    for(U i=0;i<32;++i){
        Floats x(2048,1.0f),a(256),b(256);
        math.mat(i,FfnGateInp,x.data(),a.data());math.mat(i,FfnGateInp,x.data(),b.data());
        check(a==b,"Threaded output changed.");
    }
    source::Model input(argv[1]);
    L bytes=0;U tensors=0;
    for(const auto &w:m->plan.table){
        if(w.type==Q4K)continue;
        auto *src=input.src[w.layer][w.slot];
        for(U j=0;j<w.count;++j){
            auto &b=m->blocks[w.first+j];
            U size=b.count*w.stride;
            check(!memcmp(m->tile(w.first+j),src+L(b.row)*w.stride,size),"Core mismatch");
            bytes+=size;
        }
        ++tensors;
    }
    printf("CORE tensors=%u bytes=%llu tiles=%u\n",tensors,(unsigned long long)bytes,U(m->tilesSeen));fflush(stdout);
    for(U key=0;key<ssd::total;++key){
        const B *data=m->expert(key);
        for(const auto &f:m->plan.routing.schedule){
            auto *src=input.src[key/256][expertSlot(f.kind)]+L(key%256)*ssd::matrix_bytes;
            U size=f.stride*f.rows;
            check(!memcmp(src+f.row*f.stride,data+f.data,size),"Routed mismatch");
            bytes+=size;
        }
        if(key%256==255)tensors+=3;
    }
    check(bytes==PayloadBytes && tensors==Tensors && m->expertsSeen==ssd::total && m->tilesSeen==m->plan.blocks,
          "Coverage");
    printf("PASS tensors=%u bytes=%llu experts=%u mismatches=0 seconds=%.3f\n",
           tensors,(unsigned long long)bytes,U(m->expertsSeen),now()-start);
    return 0;
}catch(const std::exception &e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
