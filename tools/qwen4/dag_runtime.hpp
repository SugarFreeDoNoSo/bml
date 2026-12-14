// The two graph workers own the same expert sockets in turns. A packet transfers
// the residual or logits AND the sequence cursor. Only the current owner can issue RPCs.
#pragma once
#include "dag_plan.hpp"
#include <fstream>
#include <condition_variable>
#include <mutex>
namespace bmlx_dag {
Program program;
static int peer=-1;
static uint64_t round_id=0,forward_bytes=0,backward_bytes=0;
static unsigned previous=0;
static bool park=true;

// One GGML team executes one bridge at a time in each stage process.
// Park the helpers while thread 0 waits on the other stage. The ordinary
// GGML barrier immediately after a custom operation otherwise busy-waits.
class PeerBarrier {
    std::mutex lock;
    std::condition_variable done;
    unsigned arrived=0, generation=0;
public:
    void finish(unsigned threads) {
        if (threads==1) return;
        std::unique_lock<std::mutex> guard(lock);
        const auto current=generation;
        if (++arrived==threads) {
            arrived=0;
            ++generation;
            guard.unlock();
            done.notify_all();
        } else {
            done.wait(guard,[&]{return generation!=current;});
        }
    }
};
static PeerBarrier barrier;
struct Frame {
    uint64_t round, length, requests, avoided;
    double barrier;
    std::array<unsigned,nodes> calls;
    uint32_t seq, kind;
};
static void configure(const std::string &bank) {
    park=getenv("BMLX_ACTIVE_WAIT")==nullptr;
    auto *stage=getenv("BMLX_STAGE");
    auto *path=getenv("BMLX_PROGRAM");
    check(stage && path,"missing stage or program");
    program.stage=std::stoi(stage);
    std::ifstream in(path);
    std::string tag,hash;
    uint64_t size;
    int count,parts;
    check((in>>tag>>hash>>size>>program.cut>>count>>parts) && tag=="BMLXDAG1" &&
          hash==bank && program.cut>0 && program.cut<layers &&
          program.stage>=1 && program.stage<=3 && count>=242 && count<=243 &&
          size>0 && size<=(128ull<<30) && parts==int((size-1)/bundle_limit+1),"DAG header");
    for(int id=1;id<=count;id++) {
        Node op;
        check((in>>op.kind>>op.layer>>op.a>>op.b>>op.c) && op.layer>=0 && op.layer<layers &&
              op.a>=0 && op.a<id && op.b>=0 && op.b<id && op.c>=0 && op.c<id,"DAG dependency");
        program.ops.push_back(op);
    }
    if (program.stage!=3) {
        check(getenv("BMLX_PEER"),"missing stage peer");
        peer=std::stoi(getenv("BMLX_PEER"));
        timeval tv{480,0};
        check(peer>=3 && !setsockopt(peer,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof tv) &&
              !setsockopt(peer,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof tv),"peer timeout");
    }
    printf("DAG stage=%d ops=%d cut=%d\n",program.stage,count,program.cut);
}
static void ready() {
    if (peer<0) return;
    unsigned value=0x44414731;
    write_all(peer,&value,sizeof value);
    read_all(peer,&value,sizeof value);
    check(value==0x44414731,"peer readiness");
}
static void send_frame(const ggml_tensor *src,unsigned kind) {
    check(src->type==GGML_TYPE_F32 && ggml_is_contiguous(src),"stage source");
    const auto &c=*remote;
    Frame f{round_id,ggml_nbytes(src),c.requests,c.avoided,c.barrier,c.calls,c.sequence,kind};
    write_all(peer,&f,sizeof f);
    write_all(peer,src->data,f.length);
    (kind==1?forward_bytes:backward_bytes)+=f.length;
}
static void receive_frame(ggml_tensor *dst,unsigned kind) {
    Frame f{};
    read_all(peer,&f,sizeof f);
    auto &c=*remote;
    check(f.round==round_id && f.kind==kind && f.seq>c.sequence && f.length==ggml_nbytes(dst)
          && dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst),"peer sequence or shape");
    read_all(peer,dst->data,f.length);
    c.sequence=f.seq;
    c.calls=f.calls;
    c.barrier=f.barrier;
    c.requests=f.requests;
    c.avoided=f.avoided;
    (kind==1?forward_bytes:backward_bytes)+=f.length;
}
static void transfer(ggml_tensor *dst,void *arg) {
    const auto op=reinterpret_cast<uintptr_t>(arg);
    if (op==1) {
        ++round_id;
        previous=remote->sequence;
        receive_frame(dst,1);
        check(remote->sequence-previous==unsigned(dst->ne[2]*top*program.cut),"front coverage");
    } else if (op==2) {
        ++round_id;
        send_frame(dst->src[0],1);
        receive_frame(dst,2);
    } else {
        send_frame(dst->src[0],2);
        memcpy(dst->data,dst->src[0]->data,ggml_nbytes(dst));
    }
}
static void apply(ggml_tensor *dst,int ith,int nth,void *arg) {
    if (!ith) transfer(dst,arg);
    if (park) barrier.finish(nth);
}
static ggml_tensor *bridge(ggml_context *ctx,ggml_tensor *x,int64_t a,int64_t b,int64_t d,uintptr_t code) {
    ggml_tensor *args[]={ggml_cont(ctx,x)};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,a,b,d,1,args,1,apply,park ? GGML_N_TASKS_MAX : 1,reinterpret_cast<void *>(code));
}
ggml_tensor *input(ggml_context *ctx,ggml_tensor *x) {
    return bridge(ctx,x,x->ne[0],x->ne[1],x->ne[2],1);
}
ggml_tensor *exchange(ggml_context *ctx,ggml_tensor *x,int64_t vocab,int64_t outputs) {
    return bridge(ctx,x,vocab,outputs,1,2);
}
ggml_tensor *reply(ggml_context *ctx,ggml_tensor *x) {
    return bridge(ctx,x,x->ne[0],x->ne[1],1,3);
}
static void report() {
    printf("PEER rounds=%llu residual=%llu logits=%llu\n",(unsigned long long)round_id,
           (unsigned long long)forward_bytes,(unsigned long long)backward_bytes);
}
}
