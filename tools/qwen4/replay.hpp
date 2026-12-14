#pragma once
#include "check.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace bmlx {
// One diagnostic case per process. History is indexed by logical prompt,
// independently of the physical row used by the backend for each prediction.
class Replay {
    std::unique_ptr<FILE,int(*)(FILE*)> stream{nullptr,&std::fclose};
    std::vector<std::vector<int>> history;
    std::string metadata;
    int first=0, vocab=0;
public:
    const std::string &header() const {return metadata;}
    bool enabled() const {return !history.empty();}
    int next(int lane,int step,int prediction) const {
        return enabled()?history.at(lane).at(step):prediction;
    }

    template<class Inputs,class End>
    void start(int begin,int steps,int n,bool fixed,int chunk,const Inputs &input,End eog,bool writer) {
        const char *path=std::getenv("BMLX_REPLAY"), *dump=std::getenv("BMLX_REPLAY_DUMP");
        if (!path && !dump) return;
        check(path && *path=='/' && dump && *dump=='/' && !std::getenv("BMLX_LOGIT_DUMP"),
                "replay requires two absolute paths and no raw logit dump");
        first=begin;
        vocab=n;
        const int lanes=int(input.size());
        std::ifstream in(path);
        std::string magic;
        int size, length, base, count;
        check((in>>magic>>size>>length>>base>>count) && magic=="BMLXH1" && size==n &&
                length==steps && base>=0 && base<=first && count>=1 && count<=4 &&
                base+count<=5 && first+lanes<=base+count,"incompatible replay history");
        history.resize(lanes);
        for (int i=base;i<base+count;++i) {
            int id;
            check((in>>id) && id==i,"replay prompt order");
            for (int k=0;k<steps;++k) {
                int tok;
                check((in>>tok) && tok>=0 && tok<n && !eog(tok),"invalid forced token");
                if (i>=first && i<first+lanes) history[i-first].push_back(tok);
            }
        }
        in>>std::ws;
        check(in.eof() && !in.bad(),"trailing replay history");
        std::ostringstream out;
        out<<"BMLXRP1 "<<n<<" "<<int(fixed)<<" "<<first<<" "<<lanes<<" "<<steps<<" "<<chunk<<"\nEOG";
        for (int i=0;i<n;++i) if (eog(i)) out<<" "<<i;
        out<<"\n";
        for (int s=0;s<lanes;++s) {
            out<<"INPUT "<<first+s;
            for (int tok:input[s]) out<<" "<<tok;
            out<<"\nHISTORY "<<first+s;
            for (int tok:history[s]) out<<" "<<tok;
            out<<"\n";
        }
        metadata=out.str();
        if (!writer) return;
        stream.reset(std::fopen(dump,"wbx"));
        check(stream.get(),"cannot create exclusive replay dump");
        check(std::fwrite(metadata.data(),1,metadata.size(),stream.get())==metadata.size(),"replay header");
    }

    void record(int lane,int step,int row,int choice,const float *scores,const char *piece,int len) {
        FILE *f=stream.get();
        const int fed=step?history.at(lane).at(step-1):-1;
        check(f && std::fprintf(f,"ROW %d %d %d %d %d %d\n",first+lane,step,row,fed,choice,len)>0 &&
                std::fwrite(scores,sizeof(float),vocab,f)==size_t(vocab) &&
                std::fwrite(piece,1,len,f)==size_t(len),"replay row");
    }

    void finish() {
        if (!stream) return;
        check(std::fputs("COMPLETE\n",stream.get())>=0 && !std::ferror(stream.get()),
                "replay footer");
        check(!std::fclose(stream.release()),"flush replay");
    }
};
}
