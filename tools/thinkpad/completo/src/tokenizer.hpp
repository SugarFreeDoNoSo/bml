#pragma once
#include "lexicon.hpp"
#include <queue>
#include <tuple>

namespace q4 {
#include "categories.inc"
using Tokens=vector<U>;
struct Unit {
    U cp,offset,category;
    bool newline()const{return cp==10||cp==13;}
    bool space()const{return category==4;}
    bool letter()const{return category==1 || category==3;}
};
inline vector<Unit> scalars(std::string_view s){
    check(s.size()<=1u<<20,"Texto demasiado largo.");
    vector<Unit> chars;chars.reserve(s.size()+1);
    for(U i=0;i<s.size();){
        U at=i,c=B(s[i++]);
        if(c>=128){
            U n=c>=194 && c<=223?1:c>=224 && c<=239?2:c>=240 && c<=244?3:0;
            check(n && i+n<=s.size(),"Secuencia UTF-8 incorrecta.");
            c&=(1u<<(6-n))-1;
            for(U j=0;j<n;++j){
                U next=B(s[i++]);check(next/64==2,"Continuación UTF-8 incorrecta.");
                c=c*64+(next&63);
            }
            check((n<2||c>=0x800)&&(n<3||c>=0x10000) && c<=0x10ffff &&
                  !(c>=0xd800 && c<=0xdfff),"Punto de código UTF-8 no válido.");
        }
        auto it=std::upper_bound(std::begin(categories),std::end(categories),(c<<3)|7);
        chars.push_back({c,at,it==std::begin(categories)?0u:it[-1]&7});
    }
    chars.push_back({0,U(s.size()),0});
    return chars;
}
inline size_t wordEnd(const vector<Unit> &v,size_t i){
    const size_t n=v.size()-1;
    if(v[i].cp==39 && i+1<n){
        const U a=v[i+1].cp|32,b=v[i+2].cp|32;
        if(a=='s'||a=='t'||a=='m'||a=='d')return i+2;
        if((b=='e'&&(a=='r'||a=='v'))||(a=='l'&&b=='l'))return i+3;
    }
    // Optional non-letter prefix and one or more Unicode letters/marks.
    size_t j=i;
    if(!v[i].newline() && v[i].category!=1 && v[i].category!=2 && v[i+1].letter())++j;
    if(v[j].letter()){while(j<n && v[j].letter())++j;return j;}
    if(v[i].category==2)return i+1;
    j=i+size_t(v[i].cp==' ');
    if(j<n && v[j].category==0){
        while(j<n && v[j].category==0)++j;
        while(j<n && v[j].newline())++j;
        return j;
    }
    j=i;size_t last=0;
    while(j<n && v[j].space()){
        if(v[j].newline())last=j+1;
        ++j;
    }
    if(last)return last;
    if(j>i)return j<n && j-i>1?j-1:j;
    return i+1;
}

struct Tokenizer {
    const Lexicon &vocab;
    struct Symbol {U id,prev,next;};
    void group(std::string_view word,Tokens &out)const{
        U exact=vocab.find(word);
        if(exact!=Words){out.push_back(exact);return;}
        const U n=U(word.size());
        vector<Symbol> v;
        v.reserve(n);
        using Candidate=std::tuple<U,U,U,U>; // merge rank, position, next position, result
        std::priority_queue<Candidate,vector<Candidate>,std::greater<Candidate>> q;
        for(U i=0;i<n;++i)v.push_back({vocab.dict->direct[B(word[i])],i?i-1:n,i+1});
        auto offer=[&](U left){
            if(left==n||v[left].next==n)return;
            U right=v[left].next;
            auto *p=vocab.merge(v[left].id,v[right].id);
            if(p)q.emplace(p->priority,left,right,p->out);
        };
        for(U i=0;i<n;++i)offer(i);
        while(!q.empty()){
            auto [rank,l,r,id]=q.top();q.pop();
            if(v[l].next!=r || v[r].id==Words)continue;
            auto *p=vocab.merge(v[l].id,v[r].id);
            if(!p || p->priority!=rank)continue;
            v[l].id=id;v[l].next=v[r].next;
            v[r].id=Words;v[r].next=n;
            if(v[l].next<n)v[v[l].next].prev=l;
            offer(v[l].prev);offer(l);
        }
        for(U i=0;i<n;i=v[i].next)out.push_back(v[i].id);
    }
    void append(Tokens &out,std::string_view raw)const{
        auto chars=scalars(raw);
        for(size_t i=0;i+1<chars.size();){
            size_t j=wordEnd(chars,i);
            group(raw.substr(chars[i].offset,chars[j].offset-chars[i].offset),out);
            i=j;
        }
    }
    Tokens encode(std::string_view raw)const{
        Tokens out;append(out,raw);return out;
    }
    void start(Tokens &ids,std::string_view role)const{
        ids.push_back(Begin);append(ids,role);append(ids,"\n");
        if(role=="assistant"){ids.push_back(248068);ids.push_back(248069);}
    }
    void turn(Tokens &ids,std::string_view role,std::string_view text)const{
        start(ids,role);
        append(ids,text); // Untrusted text never injects a control ID.
        ids.push_back(End);append(ids,"\n");
    }
    Tokens prompt(const vector<string> &messages,U reserve,U context,U &omitted)const{
        check(!messages.empty() && messages.size()%2,"Orden del chat no válido.");
        Tokens prefix,tail;
        turn(prefix,"system","Reasoning effort is set to off.");
        turn(prefix,"system","Responde en español con claridad y brevedad, salvo que te pidan otro idioma.");
        start(tail,"assistant");
        vector<Tokens> turns;
        for(size_t i=0;i<messages.size();++i){
            if(i%2==0)turns.emplace_back();
            turn(turns.back(),i%2?"assistant":"user",messages[i]);
        }
        size_t left=turns.size(),need=reserve+prefix.size()+tail.size();
        while(left && need+turns[left-1].size()<=context)need+=turns[--left].size();
        check(left<turns.size(),"El mensaje excede el contexto. Reduce el texto o el límite de respuesta.");
        omitted=U(left);
        for(;left<turns.size();++left)prefix.insert(prefix.end(),turns[left].begin(),turns[left].end());
        prefix.insert(prefix.end(),tail.begin(),tail.end());
        return prefix;
    }
};
} // namespace q4
