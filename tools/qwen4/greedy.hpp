#pragma once
#include "check.hpp"
#include <cmath>

namespace bmlx {
template<class End>
inline int greedy_token(const float *p,int n,bool fixed,int &masked,End eog) {
    check(p && n>0,"logits");
    int best=0;
    for (int i=0;i<n;++i) {
        check(std::isfinite(p[i]),"nonfinite logit");
        if (p[i]>p[best]) best=i;
    }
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
