#pragma once
#include "format.hpp"
namespace q4 {
constexpr U Capacity=1u<<19, Pairs=247587, Ordinary=248044;
struct Word {U at,len,type;};
struct Pair {U left,right,out,priority;};
struct Dictionary {
    char tag[8]={'B','M','L','X','B','P','E','1'};
    U count=Words,merges=Pairs,bytes=0,templateBytes=0;
    U direct[256]{};
    Word offsets[Words]{};
    U lookup[Capacity]{}; // word ID plus one, zero terminates a probe
    Pair pair[Capacity]{}; // priority is merge rank plus one
};
static_assert(sizeof(Dictionary)==24+1024+Words*12+Capacity*20);
inline U word_key(std::string_view v){
    U h=2166136261u;
    for(B c:v)h=(h^c)*16777619u;
    return (h^(h>>16))&(Capacity-1);
}
inline U pair_key(U a,U b){
    L h=(L(a)<<32)|b;
    h^=h>>30;h*=0xbf58476d1ce4e5b9ull;
    h^=h>>27;h*=0x94d049bb133111ebull;
    return U(h^(h>>31))&(Capacity-1);
}
struct Lexicon {
    const Dictionary *dict=nullptr;
    const char *text=nullptr;
    std::string_view piece(U id)const{
        check(id<Words,"Token fuera del vocabulario.");
        const auto &w=dict->offsets[id];return {text+w.at,w.len};
    }
    U find(std::string_view s)const{
        U i=word_key(s);
        for(U j=0;j<Capacity;++j,i=(i+1)&(Capacity-1)){
            const U v=dict->lookup[i];
            if(!v)break;
            if(piece(v-1)==s)return v-1;
        }
        return Words;
    }
    const Pair *merge(U a,U b)const{
        U i=pair_key(a,b);
        for(U j=0;j<Capacity;++j,i=(i+1)&(Capacity-1)){
            const auto &p=dict->pair[i];
            if(!p.priority)break;
            if(p.left==a && p.right==b)return &p;
        }
        return nullptr;
    }
    void load(const Mapping &m){
        check(m.size>=sizeof(Dictionary),"Falta el tokenizador BMLX.");
        dict=reinterpret_cast<const Dictionary*>(m.data);
        const auto &d=*dict;
        check(!memcmp(d.tag,"BMLXBPE1",8)&&d.count==Words&&d.merges==Pairs &&
              sizeof(Dictionary)+L(d.bytes)+d.templateBytes==m.size,"Esquema del vocabulario.");
        text=reinterpret_cast<const char*>(m.data+sizeof(Dictionary));
        U offset=0;
        for(U i=0;i<Words;++i){
            const auto &w=d.offsets[i];
            check(w.at==offset && w.len>0 && w.len<=512 && w.len<=d.bytes-offset &&
                  (i<Ordinary?w.type==1:(w.type==3||w.type==5)),"Entrada del vocabulario.");
            offset+=w.len;
        }
        check(offset==d.bytes && piece(Begin)=="<|im_start|>" && piece(End)=="<|im_end|>" &&
              piece(248068)=="<think>" && piece(248069)=="</think>","Plantilla incompatible.");
        for(U i=0;i<256;++i)check(piece(d.direct[i]).size()==1 && B(piece(d.direct[i])[0])==i,"Byte BPE.");
        U n=0,total=0;
        for(U i=0;i<Capacity;++i){
            if(d.lookup[i]){check(d.lookup[i]<=Ordinary,"Tabla de tokens.");++n;}
            auto &p=d.pair[i];
            if(p.priority){check(p.left<Ordinary && p.right<Ordinary && p.out<Ordinary &&
                                 p.priority<=Pairs,"Tabla de fusiones.");++total;}
        }
        check(n==Ordinary && total==Pairs,"Cobertura léxica incompleta.");
    }
};
} // namespace q4
