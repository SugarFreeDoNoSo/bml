// Two real CPU graphs and a Unix socket, with synthetic scores and residuals.
#define BMLX_GRAPH_ONLY
#include "cluster.hpp"
#include "greedy.hpp"
#include <sys/wait.h>
#include <limits>
using namespace bmlx;
static Cluster *remote=nullptr;
#include "dag_runtime.hpp"

static bool eog(int id) { return id==31; }

static void team(bool first,int fd) {
    using namespace bmlx_dag;
    Cluster c;
    remote=&c;
    peer=fd;
    program.stage=first?1:2;
    program.cut=20;
    ready();
    check_replay("same diagnostic inputs");
    ggml_cpu_init();
    auto *ctx=ggml_init({8*1024*1024,nullptr,false});
    auto *res=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,8,2,2);
    auto *scores=first?nullptr:ggml_new_tensor_2d(ctx,GGML_TYPE_F32,32,2);
    auto *in=first?nullptr:input(ctx,res);
    auto *out=first?exchange(ctx,res):reply(ctx,scores);
    check(first?ggml_nelements(out)==1:out->data==scores->data,"output storage");
    auto *receive=ggml_new_graph_custom(ctx,128,false);
    auto *finish=ggml_new_graph_custom(ctx,128,false);
    if (in) ggml_build_forward_expand(receive,in);
    ggml_build_forward_expand(finish,out);
    constexpr int steps=100;
    constexpr unsigned half=20*top*2;
    for (int nth:{1,2,4}) {
        auto compute=[&](ggml_cgraph *graph) {
            check(ggml_graph_compute_with_ctx(ctx,graph,nth)==GGML_STATUS_SUCCESS,"CPU graph");
        };
        std::vector<int> masked(2);
        for (int step=1;step<=steps;step++) {
            auto expected=[&](int row) {return (step+row)%30;};
            if (first) {
                std::fill_n(static_cast<float *>(res->data),32,float(step));
            } else {
                compute(receive);
                check(static_cast<float *>(in->data)[31]==float(step),"residual handoff");
                for (int row=0;row<2;row++) {
                    auto *p=static_cast<float *>(scores->data)+row*32;
                    std::fill_n(p,32,0.0f);
                    p[expected(row)]=p[30]=1; // tie goes to the lowest ID
                    if (row) p[31]=2; // suppress EOG in fixed mode
                }
            }
            c.sequence+=half;
            c.calls[first?0:1]+=half;
            compute(finish);
            // Intermediate prefill, last prefill row, or two active lanes.
            for (int row=2-step%3;row<2;row++) {
                int id=selected(32,[&] {
                    check(!first,"first stage attempted to sample");
                    return greedy_token(static_cast<float *>(out->data)+row*32,32,true,masked[row],eog);
                });
                check(id==expected(row),"selected ID or row order");
            }
        }
        sync_masked(masked,steps);
        check(masked[0]==0 && masked[1]==67,"EOG accounting");
    }
    check(c.sequence==steps*3*2*half && c.calls[0]==c.calls[1] && round_id==steps*3,
          "RPC ownership");
    check(forward_bytes==steps*3*ggml_nbytes(res) && id_bytes==300*4 &&
          control_bytes==300*sizeof(Frame)+3*2*4,"byte accounting");
    if (first) report();
    ggml_free(ctx);
    close(fd);
}

template<class F> static void rejects(F fn) {
    try { fn(); } catch (const std::runtime_error &) { return; }
    check(false,"expected rejection");
}

static void test_ids() {
    using namespace bmlx_dag;
    int pair[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"socketpair");
    float scores[32]={};
    scores[31]=1;
    int masked=0;
    auto pick=[&]{return greedy_token(scores,32,false,masked,eog);};
    program.stage=2;
    peer=pair[1];
    check(selected(32,pick)==31 && masked==0,"natural EOG");
    int32_t id;
    read_all(pair[0],&id,4);
    check(id==31,"wire ID");
    scores[0]=std::numeric_limits<float>::infinity();
    rejects([&]{selected(32,pick);});
    rejects([&]{selected(32,[]{return 32;});});
    check(recv(pair[0],&id,4,MSG_DONTWAIT)==-1 && errno==EAGAIN,"extra payload");
    program.stage=1;
    peer=pair[0];
    check_replay("A");
    program.stage=2;
    peer=pair[1];
    rejects([]{check_replay("B");});
    program.stage=1;
    peer=pair[0];
    auto read_id=[] {selected(32,[]{return 0;});};
    for (int32_t bad:{-1,32}) {
        write_all(pair[1],&bad,4);
        rejects(read_id);
    }
    write_all(pair[1],&id,2);
    close(pair[1]);
    rejects(read_id);
    close(pair[0]);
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
    test_ids();
    puts("300 peer transfers passed");
}
