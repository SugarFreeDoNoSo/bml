#include "cluster.hpp"
#include <thread>
#include <future>
using namespace bmlx;
static Cluster *remote=nullptr;
static struct {void route(int,const ggml_tensor *,int) {}} observation;
#include "async_ffn.hpp"

template<class F> void reject(F fn) {
    try {fn();} catch(const std::runtime_error &) {return;}
    check(false,"expected failure");
}

static void exercise(int delay) {
    Cluster cluster;
    remote=&cluster;
    cluster.grouped=true;
    cluster.by_arrival=true;
    int sockets[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,sockets),"socketpair");
    cluster.fd[0]=sockets[0];
    std::thread peer([&] {
        auto fd=sockets[1];
        auto h=receive(fd);
        check(h.kind==Group && h.count==top && h.row==1 && h.key==0,"batch");
        GroupBody body;
        body.read(fd,h,0,0,false);
        std::array<Reply,4> replies;
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
        for (int j=0;j<top;j++) {
            auto &r=replies[j%4];
            r.header.kind=Eval;
            r.header.key=nodes*j;
            r.header.row=j+1;
            r.header.size=sizeof(Vector);
            r.values.fill(float(j));
            if (j%4==3) send_results(fd,replies.data(),4);
        }
    });
    auto *ctx=ggml_init({16*1024*1024,nullptr,false});
    auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,1,1);
    std::fill_n(static_cast<float *>(x->data),width,1.f);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,top,1);
    for (int i=0;i<top;++i) static_cast<int*>(ids->data)[i]=i*nodes;
    auto *graph=ggml_new_graph_custom(ctx,128,false);
    auto *shared=ggml_mul_mat(ctx,ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,1024),x);
    ggml_set_zero(shared->src[0]);
    bmlx_shared(graph,shared,0);
    auto *out=async_dispatch(ctx,x,ids,0);
    ggml_build_forward_expand(graph,out);
    check(ggml_graph_compute_with_ctx(ctx,graph,2)==GGML_STATUS_SUCCESS,"graph");
    check(cluster.sequence==top && cluster.calls[0]==top,"incomplete remote work");
    for (int i=0;i<top*width;i++) check(static_cast<float*>(out->data)[i]==i/width,"slot");
    peer.join();
    close(sockets[0]);close(sockets[1]);
    ggml_free(ctx);
}
int main() {
    setenv("BMLX_OVERLAP","1",1);
    ggml_cpu_init();
    Pending first,failed,aborted;
    first.launch(0,[]{return Pending::Result{1};});
    first.outstanding.wait();
    reject([&]{first.launch(0,[]{return Pending::Result{};});});
    reject([&]{first.join(1);});
    check(first.join(0).at(0)==1 && first.joined==1,"early completion");
    reject([&]{first.join(0);});
    failed.launch(3,[]()->Pending::Result{throw std::runtime_error("disconnect");});
    reject([&]{failed.join(3);});
    check(failed.failed && !failed.joined,"propagated failure");
    aborted.launch(0,[]{return Pending::Result{2};});
    aborted.cancel();
    reject([&]{aborted.join(0);});
    for (int j=0;j<10;++j) exercise(j%2?2:0);
    check(pending.joined==10 && pending.elapsed>=pending.concurrent,"incomplete joins");
    printf("ASYNC joined=%u remote_s=%.9f before_barrier_s=%.9f wait_s=%.9f\n",
           pending.joined,pending.elapsed,pending.concurrent,pending.wait);
}
