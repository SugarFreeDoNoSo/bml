// The two graph workers own the same expert sockets in turns. A packet transfers
// the residual and sequence cursor. The acknowledgement returns ownership.
// Only the final stage reads logits. Selected tokens follow in logical row order.
#pragma once
#include "dag_plan.hpp"
#include <fstream>
#include <condition_variable>
#include <mutex>
namespace bmlx_dag {
Program program;
static int peer=-1;
static uint64_t round_id=0,forward_bytes=0,id_bytes=0,control_bytes=0;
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
static_assert(sizeof(Frame)==48+4*nodes,"unexpected peer frame layout");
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
    printf("DAG stage=%d ops=%d cut=%d protocol=2\n",program.stage,count,program.cut);
}
static void ready() {
    if (peer<0) return;
    const uint32_t expected=0x44414732u | (getenv("BMLX_REPLAY") ? 0x20000000u : 0) |
                            (getenv("BMLX_FIXED") ? 0x80000000u : 0);
    auto value=expected;
    write_all(peer,&value,sizeof value);
    read_all(peer,&value,sizeof value);
    check(value==expected,"peer version, replay or EOG mode mismatch");
}
// Before any diagnostic graph, compare the actual tokenization, EOG mask
// and full forced inputs. Never send this metadata during timed runs.
static void check_replay(const std::string &header) {
    if (program.stage==3) return;
    const uint64_t length=header.size();
    if (program.stage==1) {
        write_all(peer,&length,sizeof length);
        write_all(peer,header.data(),length);
    } else {
        uint64_t received=0;
        read_all(peer,&received,sizeof received);
        check(received==length,"peer replay size mismatch");
        std::string other(length,' ');
        read_all(peer,other.data(),length);
        check(other==header,"peer replay inputs mismatch");
    }
}
// Version 2. A residual has a tensor body. Its acknowledgement has none.
// Keep control separate from selection: the backend can split a logical batch
// and reorder its outputs. Only the suite knows which rows need a token.
enum Message : uint32_t { Residual=1, Ack=2 };
static void send_frame(const ggml_tensor *src) {
    const auto &c=*remote;
    if (src) check(src->type==GGML_TYPE_F32 && ggml_is_contiguous(src),"stage source");
    Frame f{round_id,src?ggml_nbytes(src):0,c.requests,c.avoided,c.barrier,c.calls,
            c.sequence,src?Residual:Ack};
    write_all(peer,&f,sizeof f);
    if (src) {
        write_all(peer,src->data,f.length);
        forward_bytes+=f.length;
    } else control_bytes+=sizeof f;
}
static void receive_frame(ggml_tensor *dst) {
    Frame f{};
    read_all(peer,&f,sizeof f);
    auto &c=*remote;
    check(f.round==round_id && f.kind==(dst?Residual:Ack) && f.seq>c.sequence &&
          f.length==(dst?ggml_nbytes(dst):0),"peer sequence or shape");
    if (dst) {
        check(dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst),"stage destination");
        read_all(peer,dst->data,f.length);
        forward_bytes+=f.length;
    } else control_bytes+=sizeof f;
    c.sequence=f.seq;
    c.calls=f.calls;
    c.barrier=f.barrier;
    c.requests=f.requests;
    c.avoided=f.avoided;
}

// One 32-bit ID per requested output. No calls for intermediate prefill rows.
template<class Select>
static int32_t selected(int vocab,Select local) {
    if (program.stage==3) return local();
    int32_t token;
    if (program.stage==2) {
        token=local();
        check(token>=0 && token<vocab,"invalid selected token");
        write_all(peer,&token,sizeof token);
    } else {
        read_all(peer,&token,sizeof token);
        check(token>=0 && token<vocab,"invalid peer token");
    }
    id_bytes+=sizeof token;
    return token;
}

// Fixed-length benchmarking counts suppressed EOGs at the selector. Synchronize
// these diagnostics only once per trial, outside timed inference.
static void sync_masked(std::vector<int> &counts,int steps) {
    if (program.stage==3) return;
    static_assert(sizeof(int)==4);
    const auto bytes=counts.size()*sizeof(int);
    if (program.stage==2) write_all(peer,counts.data(),bytes);
    else read_all(peer,counts.data(),bytes);
    for (int n:counts) check(n>=0 && n<=steps+1,"invalid masked count");
    control_bytes+=bytes;
}
static void transfer(ggml_tensor *dst,void *arg) {
    const auto op=reinterpret_cast<uintptr_t>(arg);
    if (op==1) {
        ++round_id;
        previous=remote->sequence;
        receive_frame(dst);
        check(remote->sequence-previous==unsigned(dst->ne[2]*top*program.cut),"front coverage");
    } else if (op==2) {
        ++round_id;
        send_frame(dst->src[0]);
        receive_frame(nullptr);
        *static_cast<float *>(dst->data)=0; // local scalar sink
    } else {
        check(op==3,"unknown bridge");
        send_frame(nullptr); // in-place view, logits stay on the final worker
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
ggml_tensor *exchange(ggml_context *ctx,ggml_tensor *x) {
    return bridge(ctx,x,1,1,1,2);
}
ggml_tensor *reply(ggml_context *ctx,ggml_tensor *x) {
    return ggml_custom_inplace(ctx,x,nullptr,0,apply,park ? GGML_N_TASKS_MAX : 1,
                               reinterpret_cast<void *>(uintptr_t(3)));
}
static void report() {
    printf("PEER rounds=%llu residual=%llu logits=0 ids=%llu id_bytes=%llu ack_stats_bytes=%llu\n",(unsigned long long)round_id,
           (unsigned long long)forward_bytes,(unsigned long long)(id_bytes/sizeof(int32_t)),
           (unsigned long long)id_bytes,(unsigned long long)control_bytes);
}
}
