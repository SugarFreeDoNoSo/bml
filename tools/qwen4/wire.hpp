#pragma once
// Linux x86-64, trusted private subnet, one connection per worker.
#include <ggml-cpu.h>
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "check.hpp"
#include <vector>

extern "C" void ggml_vec_swiglu_f32(int, float *, const float *, const float *);

namespace bmlx {
#ifndef BMLX_WORKERS
#define BMLX_WORKERS 4
#endif
constexpr int width=2048, hidden=512, layers=40, experts=256, top=8;
constexpr int nodes=BMLX_WORKERS;
static_assert(nodes==4 || nodes==16, "supported topologies: 4 or 16");
static_assert(experts%nodes==0, "expert assignment must be balanced");
constexpr unsigned limit=24576, magic=0x584c4d42, version=2;
constexpr unsigned weight_limit=1024*1024, bundle_limit=256*weight_limit;
constexpr int port=19482;
enum Kind : unsigned {Gate, Up, Down, Ready, Eval, Stop, Reuse, Group, Bundle};
struct LoadStats {
    uint64_t bytes=0,elapsed_us=0,get_us=0;
    uint32_t records=0,objects=0;
};
static_assert(sizeof(LoadStats)==32);
struct Header {
    uint32_t tag=magic, ver=version, kind=0, key=0, type=0, row=0, count=0, size=0;
};
static_assert(sizeof(Header)==32 && sizeof(float)==4);
inline double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
inline int tune(int fd) {
    check(fd>=0,"socket");
    timeval tv{480,0};
    int one=1;
    check(!setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one)) &&
          !setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof(tv)) &&
          !setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof(tv)), "socket options");
    return fd;
}
inline void write_all(int fd, const void *buf, size_t n) {
    const char *p=static_cast<const char *>(buf);
    while (n) {
        auto sent=send(fd,p,n,MSG_NOSIGNAL);
        if (sent<0 && errno==EINTR) continue;
        check(sent>0,"send");
        p+=sent;
        n-=sent;
    }
}
inline void read_all(int fd, void *buf, size_t n) {
    char *p=static_cast<char *>(buf);
    while (n) {
        auto got=::read(fd,p,n);
        if (got<0 && errno==EINTR) continue;
        check(got>0,"recv");
        p+=got;
        n-=got;
    }
}
inline Header receive(int fd) {
    Header h;
    read_all(fd,&h,sizeof h);
    check(h.tag==magic && h.ver==version && h.kind<=Bundle &&
          h.size<=(h.kind<=Down ? weight_limit : h.kind==Bundle ? bundle_limit : limit)-sizeof h,"bad record");
    return h;
}
// An outer record is a bounded stream of normal projection records.
// Check both dimensions before each read. Never allocate from the outer size.
template<class Consume>
void read_bundle(int fd,const Header &outer,unsigned node,Consume consume,unsigned partitions=nodes) {
    check((partitions==4 || partitions==16) && node<partitions && outer.kind==Bundle && outer.key==node && !outer.type && !outer.row &&
          outer.size<=bundle_limit-sizeof(Header) && outer.count &&
          outer.count<=outer.size/(sizeof(Header)+1),"bundle header");
    size_t remaining=outer.size;
    for (unsigned j=0;j<outer.count;++j) {
        check(remaining>sizeof(Header),"short bundle");
        const auto h=receive(fd);
        check(h.kind<=Down && h.key<layers*experts && h.key%partitions==node &&
              h.size && h.size<=remaining-sizeof(Header),"bundle member");
        remaining-=sizeof(Header)+h.size;
        consume(h);
    }
    check(!remaining,"bundle tail");
}
inline bool supported(uint32_t t) {
    return t==GGML_TYPE_Q4_K || t==GGML_TYPE_Q5_K || t==GGML_TYPE_Q6_K ||
           t==GGML_TYPE_Q8_0 || t==GGML_TYPE_Q4_0 || t==GGML_TYPE_Q3_K ||
           t==GGML_TYPE_Q2_K || t==GGML_TYPE_F16;
}
inline unsigned ncols(unsigned k) {return k==Down?hidden:width;}
inline unsigned nrows(unsigned k) {return k==Down?width:hidden;}
inline unsigned owner(unsigned key) {return key%nodes;}
using Vector=std::array<float,width>;
inline void finite(const Vector &x) {
    for (float v:x) check(std::isfinite(v),"non-finite projection");
}
// Each worker receives at most two activation rows and their routed slots.
// The complete group is read before the first reply, even on small TCP buffers.
struct Slot { uint32_t index, expert; };
constexpr unsigned group_rows=2, slots=group_rows*top;
static_assert(sizeof(Slot)==8 && sizeof(Header)+slots*sizeof(Slot)+group_rows*sizeof(Vector)<=limit);
// Lifetime is one immutable activation. A different input always gets a fresh object.
struct Prepared {
    alignas(64) unsigned char bytes[width*sizeof(float)];
    ggml_type format=GGML_TYPE_COUNT;
    int cols=0;
    unsigned conversions=0;
    void ensure(ggml_type t,int n,const float *input) {
        if (format==t && cols==n) return;
        auto quantize=ggml_get_type_traits_cpu(t)->from_float;
        check(quantize && ggml_row_size(t,n)<=sizeof bytes,"conversion kernel");
        quantize(input,bytes,n);
        format=t;
        cols=n;
        ++conversions;
    }
};
constexpr unsigned packed_flag=256;
constexpr unsigned packed_bytes=2336; // eight 256-element Q8_K blocks
inline void read_packed(int fd,Prepared &row) {
    check(ggml_row_size(GGML_TYPE_Q8_K,width)==packed_bytes,"Q8_K ABI");
    read_all(fd,row.bytes,packed_bytes);
    check(ggml_validate_row_data(GGML_TYPE_Q8_K,row.bytes,packed_bytes),"bad encoded row");
    row.format=GGML_TYPE_Q8_K;
    row.cols=width;
}
struct GroupBody {
    std::array<Slot,slots> jobs;
    std::array<Vector,group_rows> rows;
    std::array<Prepared,group_rows> encoded;
    void read(int fd,const Header &h,unsigned node,uint32_t last,bool packed=false) {
        check(bool(h.type&packed_flag)==packed,"activation protocol mismatch");
        unsigned count=h.type&~packed_flag;
        check(h.kind==Group && h.key<layers && h.row>last && h.row<=UINT32_MAX-slots &&
              h.count && h.count<=slots && count && count<=group_rows &&
              h.size==h.count*sizeof(Slot)+count*(packed?packed_bytes:sizeof(Vector)),"group header");
        read_all(fd,jobs.data(),h.count*sizeof(Slot));
        unsigned used=0;
        for (unsigned j=0;j<h.count;++j) {
            const auto &job=jobs[j];
            check(job.index<slots && (!j || job.index>jobs[j-1].index) &&
                  job.expert<experts && owner(h.key*experts+job.expert)==node,"group route");
            used|=1u<<(job.index/top);
        }
        check(count==((used&1)+((used>>1)&1)),"group row count");
        for (unsigned r=0;r<group_rows;++r) if (used&(1u<<r)) {
            if (packed) {read_packed(fd,encoded[r]);continue;}
            read_all(fd,rows[r].data(),sizeof(Vector));
            finite(rows[r]);
        }
    }
};
struct Activation {
    Vector x{};
    uint32_t first=0, layer=0;
    void read(int fd,const Header &h) {
        if (h.kind==Eval) {
            check(h.size==sizeof x && h.count==0,"activation size");
            read_all(fd,x.data(),sizeof x);
            finite(x);
            layer=h.key/experts;
            first=h.row;
        } else {
            check(h.kind==Reuse && first && h.count==first && h.size==0 &&
                  h.row>first && h.row-first<top && layer==h.key/experts,"activation reference");
        }
    }
};
struct Matrix {
    ggml_type type=GGML_TYPE_COUNT;
    unsigned rows=0;
    const unsigned char *mapped=nullptr;
    std::vector<unsigned char> data;
    void append(Header h, int fd) {
        check(h.kind<=Down && supported(h.type),"type");
        const auto t=static_cast<ggml_type>(h.type);
        const size_t stride=ggml_row_size(t,ncols(h.kind));
        check(h.row==rows && h.count && h.count<=nrows(h.kind)-rows &&
              h.size==h.count*stride && h.size<=weight_limit-sizeof h &&
              (!rows || t==type),"bad row coverage");
        type=t;
        if (!rows) data.resize(nrows(h.kind)*stride);
        read_all(fd,data.data()+stride*rows,h.size);
        rows+=h.count;
    }
    void apply(int cols,const float *x,float *out,Prepared &scratch) const {
        const auto *trait=ggml_get_type_traits_cpu(type);
        auto dot=trait->vec_dot;
        check(dot,"dot kernel");
        scratch.ensure(trait->vec_dot_type,cols,x);
        const size_t stride=ggml_row_size(type,cols);
        const auto *base=mapped?mapped:data.data();
        for (unsigned r=0;r<rows;r++) dot(cols,out+r,0,base+stride*r,0,scratch.bytes,0,1);
    }
    void multiply(int cols,const float *x,float *out) const {
        Prepared scratch;
        apply(cols,x,out,scratch);
    }
};
using Expert=std::array<Matrix,3>;
inline bool supports_packed(const Expert &e) {
    for (auto k:{Gate,Up}) if (ggml_get_type_traits_cpu(e[k].type)->vec_dot_type!=GGML_TYPE_Q8_K)
        return false;
    return true;
}
inline void evaluate_packed(const Expert &e,Prepared &row,float *y) {
    check(row.format==GGML_TYPE_Q8_K && row.cols==width && supports_packed(e),"incompatible packed row");
    float gate[hidden],up[hidden],act[hidden];
    e[Gate].apply(width,nullptr,gate,row);
    e[Up].apply(width,nullptr,up,row);
    ggml_vec_swiglu_f32(hidden,act,gate,up);
    e[Down].multiply(hidden,act,y);
    for (int j=0;j<width;++j) check(std::isfinite(y[j]),"non-finite projection");
}
inline void evaluate_mode(const Expert &e,const float *x,float *y,bool reuse) {
    float gate[hidden],up[hidden],act[hidden];
    Prepared scratch;
    e[Gate].apply(width,x,gate,scratch);
    if (!reuse) scratch.format=GGML_TYPE_COUNT;
    e[Up].apply(width,x,up,scratch);
    ggml_vec_swiglu_f32(hidden,act,gate,up);
    e[Down].multiply(hidden,act,y);
    for (int j=0;j<width;++j) check(std::isfinite(y[j]),"non-finite projection");
}
inline void evaluate(const Expert &e,const float *x,float *y) {
    static const bool reuse=std::getenv("BMLX_SHARE_INPUT")!=nullptr;
    evaluate_mode(e,x,y,reuse);
}
} // namespace bmlx
