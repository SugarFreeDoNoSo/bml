#pragma once
#include "wire.hpp"
#include <algorithm>

namespace bmlx {
// Compile a bounded batch into per-owner queues. Slot indices preserve router
// order regardless of dispatch order. No allocation or socket I/O here.
struct Plan {
    std::array<std::array<Slot,slots>,nodes> jobs;
    std::array<unsigned,nodes> counts{}, masks{}, order{};
    unsigned active=0;

    Plan(unsigned layer,unsigned n,const void *router,size_t stride) {
        check(n && n<=group_rows && layer<layers,"plan shape");
        for (unsigned r=0;r<n;++r) {
            auto ids=reinterpret_cast<const int32_t *>(
                static_cast<const unsigned char *>(router)+r*stride);
            for (unsigned j=0;j<top;++j) {
                check(ids[j]>=0 && ids[j]<experts,"group id");
                const unsigned e=ids[j], i=owner(layer*experts+e);
                jobs[i][counts[i]++]={r*top+j,e};
                masks[i]|=1u<<r;
            }
        }
        for (unsigned i=0;i<nodes;++i) if (counts[i]) order[active++]=i;
        std::sort(order.begin(),order.begin()+active,[&](unsigned a,unsigned b){
            return counts[a]!=counts[b] ? counts[a]>counts[b] : a<b;
        });
    }
};
} // namespace bmlx
