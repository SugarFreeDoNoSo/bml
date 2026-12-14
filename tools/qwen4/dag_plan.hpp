#pragma once
#include <ggml.h>
#include <vector>
namespace bmlx_dag {
struct Node {
    char kind;
    int layer, a, b, c;
};
struct Program {
    int stage=3, cut=0;
    std::vector<Node> ops;
    bool owns(int il) const { return stage & (il<cut ? 1:2); }
    bool ple() const {
        for (const auto &op:ops) if(op.kind=='P' && owns(op.layer)) return true;
        return false;
    }
};
extern Program program;
ggml_tensor *input(ggml_context *,ggml_tensor *);
ggml_tensor *exchange(ggml_context *,ggml_tensor *,int64_t,int64_t);
ggml_tensor *reply(ggml_context *,ggml_tensor *);
}
