// Diagnostic only. Link with -Wl,--wrap=llamafile_sgemm against the pinned CPU backend.
#include "ggml-cpu/llamafile/sgemm.h"
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <array>

namespace {
using Counts=std::array<std::atomic<unsigned long long>,10>;
Counts entered{}, used{};
const bool fallback=std::getenv("BMLX_REFERENCE_MATMUL")!=nullptr;
struct Log {
    ~Log() {
        for (size_t i=1;i<entered.size();++i) if (entered[i].load())
            std::fprintf(stderr,"SGEMM n=%zu calls=%llu served=%llu fallback=%d\n",
                         i,entered[i].load(),used[i].load(),int(fallback));
    }
} report;
}
extern "C" decltype(llamafile_sgemm) __real_llamafile_sgemm;
extern "C" bool __wrap_llamafile_sgemm(const ggml_compute_params *p,int64_t m,int64_t n,int64_t k,
    const void *a,int64_t lda,const void *b,int64_t ldb,void *c,int64_t ldc,int ta,int tb,int tc) {
    // Bin 9 also counts wider shapes. Calls are per thread, not per matrix.
    size_t bin=(n>0 && n<9)?size_t(n):9;
    ++entered[bin];
    if (fallback) return false;
    bool result=__real_llamafile_sgemm(p,m,n,k,a,lda,b,ldb,c,ldc,ta,tb,tc);
    if (result) ++used[bin];
    return result;
}
