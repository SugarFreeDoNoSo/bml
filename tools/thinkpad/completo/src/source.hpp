#pragma once
// Fixed-layout importer for the three SHA-pinned Qwen4 inputs. No general
// parser is needed: this table is never consulted until the hashes match.
// Only the offline compiler includes this file.
#include "lexicon.hpp"
#include <unordered_map>
namespace q4::source {
#include "offsets.inc"
static_assert(std::size(offsets)==Tensors);
inline constexpr const char *digests[]={
    "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
    "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
    "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"
};
struct Model {
    Mapping files[3];
    const B *src[Layers+1][Slots]{};
    explicit Model(const fs::path &where){
        constexpr L sizes[]={10948032ull,27989660224ull,4897230240ull};
        for(U i=0;i<3;++i){
            const auto name="Qwen4-35B-A3B-Q4_K_M-0000"+std::to_string(i+1)+"-of-00003.gguf";
            files[i].open(where/name,sizes[i]);
            printf("SHA256 %s\n",name.c_str());fflush(stdout);
            check(hex(files[i].hash())==digests[i],"La revisión de los pesos es distinta.");
        }
        constexpr L first=8768,second=48032,split=sizes[1]-first;
        static_assert(split+sizes[2]-second==PayloadBytes);
        vector<std::pair<L,L>> ranges;
        for(U s=0;s<Slots;++s)for(U l=0;l<=Layers;++l){
            const auto &v=shapes[s];if(!v.active(l))continue;
            check(ranges.size()<Tensors,"Demasiados tensores de origen.");
            const L pos=L(offsets[ranges.size()])*32;
            check(pos+v.bytes()<=(pos<split?split:PayloadBytes),"Matriz fuera de límites.");
            src[l][s]=(pos<split?files[1].data+first+pos:files[2].data+second+(pos-split));
            ranges.emplace_back(pos,v.bytes());
        }
        std::sort(ranges.begin(),ranges.end());
        L cursor=0;
        for(auto [at,n]:ranges){check(at==cursor,"Hueco en los pesos.");cursor+=n;}
        check(ranges.size()==Tensors && cursor==PayloadBytes,"Faltan pesos del modelo.");
    }
    static string read_string(Cursor &c){
        const auto n=c.get<L>();check(n<=65536,"Longitud del token.");
        return string(reinterpret_cast<const char*>(c.take(n)),n);
    }
    static Cursor list(const Mapping &m,L start,L length,U type,U count){
        check(start+length<=m.size,"Segmento de vocabulario.");
        Cursor c{m.data+start,size_t(length)};
        check(c.get<U>()==type && c.get<L>()==count,"Lista incompatible.");
        return c;
    }
    Object vocabulary(const fs::path &out)const{
        const Mapping &m=files[0];
        auto words=list(m,2805,4853370,8,Words);
        auto types=list(m,4856212,993292,5,Words);
        auto merges=list(m,5849537,5086380,8,Pairs);
        Cursor chat{m.data+10936124,11678};
        auto tmpl=read_string(chat);
        auto d=std::make_unique<Dictionary>();
        string text;text.reserve(4*MiB);
        // Byte-level BPE uses a reversible alphabet, independent of the system locale.
        int reverse[512];std::fill_n(reverse,512,-1);
        int ext=256;
        for(int b=0;b<256;++b){
            const bool direct=(b>=33&&b<=126)||(b>=161&&b<=172)||b>=174;
            reverse[direct?b:ext++]=b;
        }
        std::unordered_map<string,U> names;names.reserve(Words);
        for(U i=0;i<Words;++i){
            const string name=read_string(words);
            U type=types.get<U>();
            const U start=U(text.size());
            if(i<Ordinary){
                check(type==1 && names.emplace(name,i).second,"Nombre BPE repetido.");
                for(wchar_t u:wide(name)){
                    check(u<512 && reverse[u]>=0,"Alfabeto BPE.");
                    text.push_back(char(reverse[u]));
                }
            }else text+=name;
            d->offsets[i]={start,U(text.size()-start),type};
            if(i<Ordinary){
                std::string_view value(text.data()+start,text.size()-start);
                if(value.size()==1)d->direct[B(value[0])]=i;
                U p=word_key(value);
                while(d->lookup[p])p=(p+1)&(Capacity-1);
                d->lookup[p]=i+1;
            }
        }
        for(U i=0;i<Pairs;++i){
            string both=read_string(merges);
            auto split=both.find(' ');check(split!=string::npos,"Fusión BPE no válida.");
            U a=names.at(both.substr(0,split)),b=names.at(both.substr(split+1));
            both.erase(split,1);
            U p=pair_key(a,b);
            while(d->pair[p].priority)p=(p+1)&(Capacity-1);
            d->pair[p]={a,b,names.at(both),i+1};
        }
        check(!(words.left|types.left|merges.left|chat.left),"Sobran entradas del vocabulario.");
        d->bytes=U(text.size());d->templateBytes=U(tmpl.size());
        Writer w(out);
        w.put(*d);w.append(text.data(),text.size());w.append(tmpl.data(),tmpl.size());
        return {w.length,w.finish()};
    }
};
} // namespace q4::source
