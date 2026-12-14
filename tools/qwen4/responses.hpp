#pragma once
#include "wire.hpp"
#include <algorithm>
#include <poll.h>
#include <sys/uio.h>

namespace bmlx {
// Preserve the existing application frames. No duplicate serialization and
// no wire format change. A four-result flush is split into two writes.
struct Reply {
    Header header;
    Vector values;
};
static_assert(sizeof(Reply)==sizeof(Header)+sizeof(Vector));
constexpr unsigned per_write=limit/sizeof(Reply);
static_assert(per_write==2);

inline void send_results(int fd,Reply *results,unsigned count) {
    check(count>=1 && count<=4,"result count");
    for (unsigned i=0;i<count;i+=per_write) {
        const unsigned n=std::min(count-i,per_write);
        iovec parts[per_write];
        for (unsigned j=0;j<n;j++) parts[j]={&results[i+j],sizeof(Reply)};
        unsigned first=0;
        while (first<n) {
            msghdr msg{};
            msg.msg_iov=parts+first;
            msg.msg_iovlen=n-first;
            auto sent=sendmsg(fd,&msg,MSG_NOSIGNAL);
            if (sent<0 && errno==EINTR) continue;
            check(sent>0,"send results");
            size_t bytes=sent;
            while (bytes && first<n) {
                auto &v=parts[first];
                auto used=std::min(bytes,v.iov_len);
                v.iov_base=static_cast<unsigned char*>(v.iov_base)+used;
                bytes-=used;
                v.iov_len-=used;
                if (!v.iov_len) ++first;
            }
        }
    }
}

inline void validate_reply(const Header &h,unsigned key,unsigned seq) {
    check(h.tag==magic && h.ver==version && h.kind==Eval && h.key==key && h.row==seq &&
          h.size==sizeof(Vector) && !h.type && !h.count,"group reply");
}

// Each owner keeps its existing ordered sequence. Only the arrival order
// across owners is relaxed. No partial row is published.
template<class Schedule>
inline void collect_ready(const std::array<int,nodes> &fd,const Schedule &plan,
                          unsigned layer,unsigned base,float *out,int timeout_ms=480000) {
    std::array<pollfd,nodes> sockets{};
    std::array<unsigned,nodes> done{},bytes{};
    std::array<Reply,nodes> result;
    unsigned pending=0;
    for (int i=0;i<nodes;i++) {
        sockets[i]={plan.counts[i]?fd[i]:-1,POLLIN,0};
        pending+=plan.counts[i];
    }
    const double deadline=now()+timeout_ms*.001;
    while (pending) {
        int ms=int(std::ceil((deadline-now())*1000));
        check(ms>0,"result timeout");
        int n=poll(sockets.data(),nodes,ms);
        if (n<0 && errno==EINTR) continue;
        check(n>0,"result timeout");
        for (int i=0;i<nodes;++i) if (sockets[i].revents) {
            auto &r=result[i];
            auto p=reinterpret_cast<unsigned char*>(&r);
            auto got=recv(fd[i],p+bytes[i],sizeof r-bytes[i],MSG_DONTWAIT);
            if (got<0 && (errno==EINTR || errno==EAGAIN)) continue;
            check(got>0,"short result");
            bytes[i]+=got;
            if (bytes[i]<sizeof(Header)) continue;
            auto job=plan.jobs[i][done[i]];
            validate_reply(r.header,layer*experts+job.expert,base+job.index);
            if (bytes[i]<sizeof r) continue;
            finite(r.values);
            memcpy(out+job.index*width,r.values.data(),sizeof(Vector));
            --pending;
            bytes[i]=0;
            if (++done[i]==plan.counts[i]) sockets[i].fd=-1;
        }
    }
}
}
