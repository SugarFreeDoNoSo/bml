#include "admission.hpp"
#include <cstdio>
using namespace bmlx;
int main() {
    int states[2]={};
    auto clear=[&](int i){states[i]=0;};
    Admission a(2,2,1);
    for (int i=0;i<5;i++) a.add(0,i,12,i==0?1:-1,"a");
    a.add(2,1,1,2,"b");
    a.admit(0,5,clear);
    auto old=a.ticket(0), live=a.ticket(1);
    states[0]=10; states[1]=9;
    a.resolve(live).output.push_back(100);
    check(a.jobs[4].terminal=="rejected","saturation");
    a.admit(1,6,clear);
    auto replacement=a.ticket(0);
    check(states[0]==0 && states[1]==9 && replacement.id==2 &&
          replacement.generation==2 && a.jobs[0].terminal=="cancelled","recycle");
    bool rejected=false;
    try {a.resolve(old).output.push_back(99);} catch(const std::runtime_error &) {rejected=true;}
    check(rejected && a.resolve(replacement).output.empty(),"old completion");
    a.finish(replacement,"eog",clear);
    a.admit(2,7,clear);
    check(a.resolve(live).output==std::vector<int>{100} && a.jobs[3].terminal=="timeout"
          && a.jobs[5].terminal=="cancelled","continuing request");
    a.finish(live,"limit",clear);
    check(a.done() && !states[1],"lifecycle");
    puts("service admission passed");
}
