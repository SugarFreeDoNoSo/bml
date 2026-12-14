#pragma once
#include "overlap.hpp"

// One CPU backend. The marker depends on the router. The join depends on
// the marker and shared FFN, before ggml's original weighted reduction.
namespace {
thread_local ggml_tensor *shared_ffn=nullptr;
thread_local ggml_cgraph *ffn_graph=nullptr;
thread_local int shared_layer=-1;
Pending pending;

void start_remote(ggml_tensor *marker,int ith,int,void *arg) {
    if (ith) return;
    const int layer=int(reinterpret_cast<uintptr_t>(arg))-1;
    const auto *x=marker->src[0], *ids=marker->src[1];
    const auto rows=x->ne[2];
    check(!remote->local && remote->grouped && rows>=1 && rows<=32 &&
          x->type==GGML_TYPE_F32 && x->ne[0]==width && x->ne[1]==1 && x->ne[3]==1 && x->nb[0]==4 &&
          ids->type==GGML_TYPE_I32 && ids->ne[0]==top && ids->ne[1]==rows && ids->nb[0]==4,
          "async requires grouped remote inputs");
    if (remote->cover) remote->coverage.consume(layer,int(rows));
    observation.route(layer,ids,int(rows));
    // ggml may recycle both source buffers as soon as this node returns.
    std::vector<Vector> input(rows);
    std::vector<std::array<int32_t,top>> route(rows);
    for (int i=0;i<rows;++i) {
        memcpy(input[i].data(),static_cast<char*>(x->data)+i*x->nb[2],sizeof(Vector));
        memcpy(route[i].data(),static_cast<char*>(ids->data)+i*ids->nb[1],top*sizeof(int32_t));
    }
    pending.launch(layer,[rows,layer,a=std::move(input),b=std::move(route)] {
        Pending::Result output(rows*top*width);
        for (int64_t r=0;r<rows;r+=group_rows)
            remote->group(layer,std::min<int64_t>(group_rows,rows-r),a[r].data(),sizeof(Vector),
                          b[r].data(),sizeof(b[0]),output.data()+r*top*width);
        return output;
    });
    *static_cast<int32_t*>(marker->data)=layer;
}
void join_remote(ggml_tensor *dst,int ith,int,void *arg) {
    if (ith) return;
    int layer=int(reinterpret_cast<uintptr_t>(arg))-1;
    check(*static_cast<int32_t*>(dst->src[0]->data)==layer,"async layer mismatch");
    auto data=pending.join(layer);
    check(ggml_is_contiguous(dst) && data.size()*sizeof(float)==ggml_nbytes(dst),"async output size");
    memcpy(dst->data,data.data(),ggml_nbytes(dst));
}
struct Drain {
    Cluster &c;
    ~Drain() {
        if (pending.outstanding.valid()) {
            for (int fd:c.fd) if (fd>=0) shutdown(fd,SHUT_RDWR);
            pending.cancel();
        }
    }
};
}
bool bmlx_overlap() {
    return remote && !remote->local && std::getenv("BMLX_OVERLAP");
}
void bmlx_shared(ggml_cgraph *g,ggml_tensor *t,int layer) {
    check(!shared_ffn && t && g && bmlx_overlap(),"shared branch");
    ffn_graph=g;
    shared_ffn=t;
    shared_layer=layer;
}
static ggml_tensor *async_dispatch(ggml_context *ctx,ggml_tensor *x,ggml_tensor *ids,int layer) {
    check(shared_ffn && layer==shared_layer,"missing shared branch");
    ggml_tensor *args[]={x,ids};
    auto *arg=reinterpret_cast<void *>(uintptr_t(layer+1));
    auto *marker=ggml_custom_4d(ctx,GGML_TYPE_I32,1,1,1,1,args,2,start_remote,1,arg);
    ggml_build_forward_expand(ffn_graph,marker);
    ggml_build_forward_expand(ffn_graph,shared_ffn);
    ggml_tensor *deps[]={marker,shared_ffn};
    shared_ffn=nullptr;
    ffn_graph=nullptr;
    return ggml_custom_4d(ctx,GGML_TYPE_F32,width,top,x->ne[2],1,deps,2,join_remote,1,arg);
}
