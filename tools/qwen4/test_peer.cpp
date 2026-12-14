// In-process teams and a real Unix socket pair, without inference or a model.
#define BMLX_GRAPH_ONLY
#include "cluster.hpp"
#include <sys/wait.h>
#include <thread>
using namespace bmlx;
static Cluster *remote=nullptr;
#include "dag_runtime.hpp"

static void team(bool first,int fd) {
    using namespace bmlx_dag;
    Cluster c;
    remote=&c;
    peer=fd;
    program.stage=first?1:2;
    program.cut=20;
    auto *ctx=ggml_init({1024*1024,nullptr,false});
    auto *res=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,8,2,2);
    auto *scores=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32,2);
    auto *result=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32,2);
    result->src[0]=first?res:scores;
    constexpr int steps=100;
    constexpr unsigned half=20*top*2;
    auto invoke=[](ggml_tensor *t,int ith,int nth,uintptr_t op) {
        bmlx_dag::apply(t,ith,nth,reinterpret_cast<void *>(op));
    };
    // Simulate the trailing GGML synchronization even if the leader finishes last.
    PeerBarrier sync;
    for (int nth:{1,2,4}) {
        std::vector<std::thread> threads;
        for (int ith=0;ith<nth;ith++) threads.emplace_back([&,ith]{
            for (int step=1;step<=steps;step++) {
                if (first) {
                    if (!ith) {
                        c.sequence+=half;
                        c.calls[0]+=half;
                        std::fill_n(static_cast<float *>(res->data),32,float(step));
                    }
                    invoke(result,ith,nth,2);
                    if (!ith) check(static_cast<float *>(result->data)[63]==-float(step),"logits handoff");
                } else {
                    invoke(res,ith,nth,1);
                    if (!ith) {
                        check(static_cast<float *>(res->data)[31]==float(step),"residual handoff");
                        c.sequence+=half;
                        c.calls[1]+=half;
                        std::fill_n(static_cast<float *>(scores->data),64,-float(step));
                    }
                    invoke(result,ith,nth,3);
                }
                sync.finish(nth);
            }
        });
        for (auto &t:threads) t.join();
    }
    check(c.sequence==steps*3*2*half && c.calls[0]==c.calls[1] && round_id==steps*3,
          "RPC ownership");
    check(forward_bytes==steps*3*ggml_nbytes(res) && backward_bytes==steps*3*ggml_nbytes(scores),
          "byte accounting");
    ggml_free(ctx);
    close(fd);
}
int main() {
    int pair[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"socketpair");
    auto child=fork();
    check(child>=0,"fork");
    if (!child) {
        close(pair[0]);
        team(false,pair[1]);
        _exit(0);
    }
    close(pair[1]);
    team(true,pair[0]);
    int status;
    check(waitpid(child,&status,0)==child && WIFEXITED(status) && !WEXITSTATUS(status),"peer failed");
    puts("300 peer transfers passed");
}
