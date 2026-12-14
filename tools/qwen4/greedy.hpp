#pragma once
#include "select_max.hpp"
#include <cmath>

namespace bmlx {
template<class End>
inline int greedy_token(const float *p,int n,bool fixed,int &masked,End eog) {
    check(p && n>0,"logits");
    int best=selector().maximum(p,n);
    if (fixed && eog(best)) {
        ++masked;
        best=-1;
        for (int i=0;i<n;++i) if ((best<0 || p[i]>p[best]) && !eog(i))
            best=i;
        check(best>=0,"no non-EOG token");
    }
    return best;
}
}
