#pragma once
#include "network.hpp"

namespace q4 {
constexpr U MaxContext=4096, MaxReply=1024;
struct Progress {
    U input=0,used=0,reused=0,omitted=0,generated=0;
    double first=0,last=0,elapsed=0;
    L ram=0;
    double rate() const {return generated>1 && last>first?(generated-1)/(last-first):0;}
};
struct Result : Progress {
    U terminal=Words,uniqueExperts=0,uniqueTiles=0;
    Stats stats;
    Tokens ids,prompt;
    string answer,scoreHash;
    const char *reason() const {
        if(terminal==Words)return "limit";
        return terminal==End||terminal==Pad?"end":"special";
    }
};
using Stream=std::function<void(const Progress &,std::string_view)>;

// Pieces may divide a UTF-8 scalar across two or more output tokens. Deliver
// complete scalars to the CLI and native edit controls, even at the token cap.
struct Utf8Stream {
    string held;
    U need=0;
    string append(std::string_view bytes){
        string out;
        for(B b:bytes){
            if(need){
                if(b/64==2){
                    held+=char(b);
                    if(!--need){
                        const B lead=held[0],second=held[1];
                        if((lead==0xe0 && second<0xa0)||(lead==0xed && second>=0xa0)||
                           (lead==0xf0 && second<0x90)||(lead==0xf4 && second>=0x90))
                            out+="\xef\xbf\xbd";
                        else out+=held;
                        held.clear();
                    }
                    continue;
                }
                held.clear();need=0;out+="\xef\xbf\xbd";
            }
            if(b<128){
                if(!b)out+="\xef\xbf\xbd";
                else out+=char(b);
            }else if(b>=0xc2 && b<=0xf4){
                need=b<=0xdf?1:b<=0xef?2:3;
                held+=char(b);
            }else out+="\xef\xbf\xbd";
        }
        return out;
    }
};

class Session {
    fs::path location;
    std::unique_ptr<Model> model;
    std::unique_ptr<Network> network;
public:
    L limit=0;
    explicit Session(fs::path path):location(std::move(path)){}
    Model &open(){
        if(!model){
            limit=tune();
            model=std::make_unique<Model>(location);
        }
        return *model;
    }
    bool loaded()const{return bool(model);}
    void release(){network.reset();model.reset();limit=0;}
    void clear(){if(network)network->clear();}
    Result run(const vector<string> &messages,U maximum,U context,
               std::atomic<bool> &stop,const Stream &emit={},bool scores=false){
        const double start=now();
        check(maximum>0 && maximum<=MaxReply && context<=MaxContext && context>maximum,
              "Límites de contexto o de respuesta incorrectos.");
        if(stop)throw Interrupted();
        auto &m=open();
        Result r;
        r.prompt=Tokenizer{m.vocab}.prompt(messages,maximum,context,r.omitted);
        r.input=U(r.prompt.size());
        if(!network)network=std::make_unique<Network>(m);
        Network &net=*network;
        net.cancel=&stop;
        net.stats={};
        r.used=r.reused=net.retain(r.prompt);
        std::unique_ptr<Sha> sha;
        if(scores)sha=std::make_unique<Sha>();
        auto notify=[&](std::string_view piece={}){
            r.elapsed=now()-start;
            r.ram=working();
            if(emit)emit(r,piece);
        };
        try{
            notify();
            while(r.used<r.input){
                U n=std::min(32u,r.input-r.used);
                net.forward(r.prompt.data()+r.used,n,r.used+n==r.input);
                r.used+=n;
                if(r.used<r.input)notify();
            }
            Utf8Stream text;
            while(r.generated<maximum){
                if(stop)throw Interrupted();
                U id=net.greedy();
                double elapsed=now()-start;
                if(sha)sha->add(net.logits.data(),Words*sizeof(float));
                if(id>=Ordinary){r.terminal=id;break;}
                if(!r.generated)r.first=elapsed;
                r.last=elapsed;
                r.ids.push_back(id);++r.generated;
                string bytes=text.append(m.vocab.piece(id));
                r.answer+=bytes;
                notify(bytes);
                if(r.generated<maximum)net.forward(&id,1);
            }
            if(sha)r.scoreHash=hex(sha->finish());
            r.stats=net.stats;r.uniqueExperts=m.expertsSeen;r.uniqueTiles=m.tilesSeen;
            r.elapsed=now()-start;r.ram=working();
            net.cancel=nullptr;
            return r;
        }catch(...){
            net.cancel=nullptr;
            // A stopped forward pass can leave a partial layer in memory.
            // Never reuse that prefix on the next turn.
            net.clear();
            throw;
        }
    }
};
} // namespace q4
