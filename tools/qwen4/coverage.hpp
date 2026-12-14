#pragma once
#include "check.hpp"
#include <array>
#include <cstdlib>
#include <string>

namespace bmlx {
enum class Output {Full,Auxiliary,Selective};
inline Output output_policy() {
    auto *setting=std::getenv("BMLX_OUTPUT");
    const std::string name=setting?setting:"full";
    if (name=="full") return Output::Full;
    if (name=="auxiliary") return Output::Auxiliary;
    check(name=="selective","unknown output policy");
    return Output::Selective;
}
inline int projections(Output mode,int count,bool final) {
    if (mode==Output::Full) return count;
    return final || mode==Output::Auxiliary ? 1 : 0;
}
// Rows are consumed in backend order. The dispatch callback for a row executes
// exactly eight slots. Physical micro-batches can split the declared extent.
struct Coverage {
    std::array<int,40> remaining{},observed{};
    int start=0,stop=40;
    void declare(int rows,int last,int begin=0,int end=40) {
        check(rows>0 && last>=0 && last<=rows && begin>=0 && begin<end && end<=40,"layer extent");
        start=begin;
        stop=end;
        for (int i=0;i<40;i++) remaining[i]=(i<begin || i>=end)?0:(i==39?last:rows);
    }
    void consume(int layer,int rows) {
        check(layer>=start && layer<stop && rows>0 && rows<=remaining[layer],"unexpected layer rows");
        remaining[layer]-=rows;
        observed[layer]+=rows;
    }
    void finish() const {
        for (int k:remaining) check(!k,"missing layer rows");
    }
};
}
