#pragma once
#include "lexicon.hpp"
namespace q4 {
struct Model {
    fs::path dir;
    Hash identity{};
    Program plan{};
    Lexicon vocab;
    Mapping index,tokenizer,weights[MaxFiles],bank[ssd::bundle_count];
    const Block *blocks=nullptr;
    const Tensor *table[GlobalLayer+1][Slots]{};
    std::unique_ptr<std::atomic<B>[]> verified;
    std::atomic<U> expertsSeen{0},tilesSeen{0};
    double openMs=0;
    L fileBytes=0;
    U fileCount()const{return plan.files+ssd::bundle_count+3;}
    explicit Model(const fs::path &path):dir(path){
        const double start=now();
        cpu();
        Mapping seal;seal.open(dir/sealName,sizeof(Object));
        Object o;memcpy(&o,seal.data,sizeof o);
        check(o.bytes>=sizeof(Program) && hex(o.hash)==indexSha,"Sello BMLX incorrecto.");
        index.open(dir/indexName,o.bytes,32*MiB);
        identity=index.hash();
        check(identity==o.hash && index.size>=sizeof(Program),"Índice BMLX dañado.");
        memcpy(&plan,index.data,sizeof plan);
        check(index.size==sizeof(Program)+L(plan.blocks)*sizeof(Block),"Longitud del índice BMLX.");
        blocks=reinterpret_cast<const Block*>(index.data+sizeof(Program));
        validate(plan,blocks);
        for(auto &t:plan.table)table[t.layer][t.slot]=&t;
        tokenizer.open(dir/vocabName,plan.vocab.bytes);
        check(tokenizer.hash()==plan.vocab.hash,"Vocabulario BMLX dañado.");
        vocab.load(tokenizer);
        fileBytes=seal.size+index.size+tokenizer.size;
        for(U i=0;i<plan.files;++i){
            weights[i].open(dir/filename(i),plan.weights[i].bytes);
            fileBytes+=weights[i].size;
        }
        for(U i=0;i<ssd::bundle_count;++i){
            bank[i].open(dir/ssd::name(i),plan.bank[i].bytes);
            const auto h=ssd::outer(i);
            check(!memcmp(bank[i].data,&h,sizeof h),"Cabecera de experto BMLX dañada.");
            fileBytes+=bank[i].size;
        }
        verified.reset(new std::atomic<B>[plan.blocks+ssd::total]);
        for(U i=0;i<plan.blocks+ssd::total;++i)verified[i].store(0,std::memory_order_relaxed);
        openMs=(now()-start)*1000;
    }
    const Tensor &get(U l,Slot s)const{
        check(l<=GlobalLayer && s<Slots && table[l][s],"Matriz inexistente.");
        return *table[l][s];
    }
    const B *tile(U i){
        check(i<plan.blocks,"Bloque fuera de rango.");
        auto p=weights[i/PerFile].data+size_t(i%PerFile)*Tile;
        if(!verified[i].load(std::memory_order_relaxed)){
            check(crc(p,Tile)==blocks[i].crc,"Error de integridad en un bloque del núcleo.");
            if(!verified[i].exchange(1,std::memory_order_relaxed))++tilesSeen;
        }
        return p;
    }
    const B *row(const Tensor &t,U r=0){
        check(t.type!=Q4K && r<t.rows,"Fila fuera de rango.");
        return tile(t.first+r/t.perTile)+(r%t.perTile)*t.stride;
    }
    const float *fp(U l,Slot s,U r=0){
        const auto &t=get(l,s);
        check(t.type==Float,"Se requiere una fila F32.");
        return reinterpret_cast<const float*>(row(t,r));
    }
    const B *expert(U key){
        check(key<ssd::total,"Experto fuera de rango.");
        auto &a=plan.routing.address[key];const auto *p=bank[a.file].data+a.offset;
        auto &flag=verified[plan.blocks+key];
        if(!flag.load(std::memory_order_relaxed)){
            check(ssd::match_headers(plan.routing,p,key) && ssd::crc_expert(p)==a.crc,
                  "Error de integridad en un experto.");
            if(!flag.exchange(1,std::memory_order_relaxed))++expertsSeen;
        }
        return p;
    }
    void verifyAll(const std::atomic<bool> *stop=nullptr){
        // Full preflight is explicit. Normal chat verifies each tile on first access.
        for(U i=0;i<plan.files;++i){
            check(!stop || !stop->load(),"Verificación cancelada.");
            check(weights[i].hash()==plan.weights[i].hash,"SHA-256 de núcleo incorrecto.");
            for(U j=i*PerFile;j<std::min(plan.blocks,(i+1)*PerFile);++j)tile(j);
        }
        for(U i=0;i<ssd::bundle_count;++i){
            check(!stop || !stop->load(),"Verificación cancelada.");
            check(bank[i].hash()==plan.bank[i].hash,"SHA-256 de expertos incorrecto.");
            for(U j=0;j<ssd::per_bundle;++j)
                expert((i/ssd::parts*ssd::per_bundle+j)*ssd::parts+i%ssd::parts);
        }
        check(tilesSeen==plan.blocks && expertsSeen==ssd::total,"Verificación incompleta.");
    }
};
} // namespace q4
