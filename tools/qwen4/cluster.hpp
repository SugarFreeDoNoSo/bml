#pragma once
#include "wire.hpp"
#include <gguf.h>
#include <algorithm>
#include <memory>
#include <string>
#include <poll.h>

namespace bmlx {
struct Cluster {
    std::array<int,nodes> fd;
    std::array<unsigned,nodes> calls{};
    std::array<uint64_t,nodes> bytes{};
    uint32_t sequence=0;
    double barrier=0;
    bool reuse=false, grouped=false;
    uint64_t requests=0;
    FILE *macros=nullptr;
    uint64_t avoided=0;
    FILE *sample=nullptr;

    Cluster() { fd.fill(-1); }
    ~Cluster() { for (int s:fd) if (s>=0) close(s); }

    void connect_workers() {
        const int server=socket(AF_INET,SOCK_STREAM,0);
        sockaddr_in a{};
        a.sin_family=AF_INET;
        a.sin_port=htons(port);
        a.sin_addr.s_addr=htonl(INADDR_ANY);
        int one=1;
        setsockopt(server,SOL_SOCKET,SO_REUSEADDR,&one,sizeof one);
        check(!bind(server,(sockaddr *)&a,sizeof a) && !listen(server,nodes),"listen");
        printf("LISTEN %d\n",port);
        const double until=now()+240;
        for (unsigned i=0;i<nodes;i++) {
            pollfd p{server,POLLIN,0};
            int ms=int((until-now())*1000);
            check(ms>0 && poll(&p,1,ms)>0,"worker join timeout");
            fd[i]=tune(accept(server,nullptr,nullptr));
            Header hello;
            hello.kind=Ready;
            hello.key=i;
            hello.count=nodes;
            write_all(fd[i],&hello,sizeof hello);
            printf("JOIN %u\n",i);
        }
        close(server);
    }

    // Preserve native quantized rows. Records carry their own row coverage.
    void pack(unsigned key, unsigned kind, ggml_type type, const unsigned char *src,
              std::vector<unsigned char> &out) {
        const size_t stride=ggml_row_size(type,ncols(kind));
        const unsigned step=(limit-sizeof(Header))/stride;
        if (macros && key%experts==0 && (key/experts)%13==0) {
            Header h;
            h.key=key;
            h.kind=kind;
            h.type=type;
            h.count=nrows(kind);
            h.size=h.count*stride;
            check(fwrite(&h,1,sizeof h,macros)==sizeof h &&
                  fwrite(src,1,h.size,macros)==h.size,"macro sample");
        }
        check(step>0,"row too wide");
        for (unsigned row=0;row<nrows(kind);row+=step) {
            Header h;
            h.kind=kind;
            h.key=key;
            h.type=type;
            h.row=row;
            h.count=std::min(step,nrows(kind)-row);
            h.size=stride*h.count;
            const auto *p=reinterpret_cast<const unsigned char *>(&h);
            // Sample two experts per layer and projection, before transport.
            if (sample && row==0 && (key%experts==0 || key%experts==127)) {
                check(fwrite(p,1,sizeof h,sample)==sizeof h &&
                      fwrite(src,1,h.size,sample)==h.size,"sample write");
            }
            out.insert(out.end(),p,p+sizeof h);
            out.insert(out.end(),src+stride*row,src+stride*row+h.size);
        }
    }

    void distribute(int nfiles, char **paths) {
        auto begin=now();
        std::array<std::array<bool,3>,layers> seen{};
        unsigned tensors=0;
        for (int s=0;s<nfiles;s++) {
            std::unique_ptr<FILE,decltype(&fclose)> file(fopen(paths[s],"rb"),fclose);
            check(file!=nullptr,"GGUF open");
            std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
                gguf_init_from_file(paths[s],{true,nullptr}),gguf_free);
            auto *g=meta.get();
            check(g,"GGUF header");
            for (int64_t id=0;id<gguf_get_n_tensors(g);id++) {
                int layer;
                char label[64]{};
                const auto *name=gguf_get_tensor_name(g,id);
                if (sscanf(name,"blk.%d.%63s",&layer,label)!=2) continue;
                const std::string tag(label);
                const bool fused=tag=="ffn_gate_up_exps.weight";
                const unsigned k=fused || tag=="ffn_gate_exps.weight" ? Gate :
                    tag=="ffn_up_exps.weight" ? Up : tag=="ffn_down_exps.weight" ? Down : Ready;
                if (k==Ready) continue;
                auto type=gguf_get_tensor_type(g,id);
                const auto *shape=gguf_get_tensor_ne(g,id);
                check(layer>=0 && layer<layers && !seen[layer][k] &&
                      (!fused || !seen[layer][Up]),"duplicate projection");
                seen[layer][k]=true;
                if (fused) seen[layer][Up]=true;
                check(shape[0]==ncols(k) && shape[1]==nrows(k)*(fused?2:1) &&
                      shape[2]==experts && shape[3]==1 && supported(type),"expert layout");
                size_t size=ggml_row_size(type,ncols(k))*shape[1];
                check(size*experts==gguf_get_tensor_size(g,id),"tensor bytes");
                check(!fseeko(file.get(),gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id),
                              SEEK_SET),"seek");
                std::vector<unsigned char> data(size),frames;
                frames.reserve(size+size/16);
                for (unsigned e=0;e<experts;e++) {
                    check(fread(data.data(),1,size,file.get())==size,"short projection");
                    const unsigned key=layer*experts+e, node=owner(key);
                    frames.clear();
                    pack(key,k,type,data.data(),frames);
                    if (fused) pack(key,Up,type,data.data()+size/2,frames);
                    write_all(fd[node],frames.data(),frames.size());
                    bytes[node]+=frames.size();
                }
                if (++tensors%10==1) printf("PACK %u %s %s %.3f\n",tensors,name,
                                             ggml_type_name(type),now()-begin);
            }
        }
        for (const auto &row:seen) for (bool ok:row) check(ok,"missing projection");
        unsigned peak=0;
        for (unsigned i=0;i<nodes;i++) {
            Header h;
            h.kind=Ready;
            write_all(fd[i],&h,sizeof h);
            auto ack=receive(fd[i]);
            check(ack.kind==Ready && ack.key==i && ack.count==layers*experts/nodes,"ack");
            check(ack.type==1,"worker thread count");
            printf("WORKER id=%u threads=%u experts=%u rss_kib=%u\n",i,ack.type,ack.count,ack.row);
            peak=std::max(peak,ack.row);
        }
        printf("RESIDENT nodes=%d max_bytes=%llu max_rss_kib=%u seconds=%.4f\n",
               nodes,(unsigned long long)*std::max_element(bytes.begin(),bytes.end()),peak,now()-begin);
    }

    void group(unsigned layer,unsigned n,const void *inputs,size_t input_stride,
               const void *router,size_t router_stride,float *out) {
        const double start=now();
        check(n && n<=group_rows && layer<layers && sequence<UINT32_MAX-2*slots,"group range");
        const unsigned base=sequence+1;
        sequence+=n*top;
        std::array<std::array<Slot,slots>,nodes> jobs;
        std::array<unsigned,nodes> counts{},masks{};
        for (unsigned r=0;r<n;++r) {
            auto ids=reinterpret_cast<const int32_t *>(
                static_cast<const unsigned char *>(router)+r*router_stride);
            for (unsigned j=0;j<top;++j) {
                check(ids[j]>=0 && ids[j]<experts,"group id");
                const unsigned e=ids[j], i=owner(layer*experts+e);
                jobs[i][counts[i]++]={r*top+j,e};
                masks[i]|=1u<<r;
            }
        }
        std::array<unsigned char,limit> packet;
        for (unsigned i=0;i<nodes;++i) if (counts[i]) {
            Header h;
            h.kind=Group;
            h.key=layer;
            h.row=base;
            h.count=counts[i];
            h.size=h.count*sizeof(Slot);
            auto *data=packet.data()+sizeof h;
            memcpy(data,jobs[i].data(),h.size);
            for (unsigned r=0;r<n;++r) if (masks[i]&(1u<<r)) {
                memcpy(data+h.size,static_cast<const unsigned char *>(inputs)+r*input_stride,
                       sizeof(Vector));
                ++h.type;
                h.size+=sizeof(Vector);
            }
            avoided+=h.count-h.type;
            memcpy(packet.data(),&h,sizeof h);
            write_all(fd[i],packet.data(),sizeof h+h.size);
            ++requests;
        }
        for (unsigned i=0;i<nodes;++i) for (unsigned j=0;j<counts[i];++j) {
            const Slot job=jobs[i][j];
            const auto h=receive(fd[i]);
            check(h.kind==Eval && h.key==layer*experts+job.expert && h.row==base+job.index &&
                  h.size==sizeof(Vector) && !h.type && !h.count,"group reply");
            Vector y;
            read_all(fd[i],y.data(),sizeof y);
            finite(y);
            memcpy(out+job.index*width,y.data(),sizeof y);
            ++calls[i];
        }
        barrier+=now()-start;
    }

    void compute(int layer,const float *x,const int32_t *ids,float *out) {
        const auto t=now();
        requests+=top;
        std::array<Header,top> req;
        std::array<unsigned,nodes> first{};
        for (int j=0;j<top;j++) {
            check(ids[j]>=0 && ids[j]<experts,"expert id");
            Header &h=req[j];
            h.kind=Eval;
            h.key=layer*experts+ids[j];
            h.row=++sequence;
            h.size=sizeof(Vector);
            const auto i=owner(h.key);
            if (reuse && first[i]) {
                h.kind=Reuse;
                h.size=0;
                h.count=first[i];
                write_all(fd[i],&h,sizeof h);
                h.size=sizeof(Vector); // response always carries the projection
                ++avoided;
            } else {
                first[i]=h.row;
                write_all(fd[i],&h,sizeof h);
                write_all(fd[i],x,sizeof(Vector));
            }
        }
        for (int j=0;j<top;j++) {
            const auto i=owner(req[j].key);
            const auto ack=receive(fd[i]);
            check(!memcmp(&ack,&req[j],sizeof ack),"reply identity");
            Vector y;
            read_all(fd[i],y.data(),sizeof y);
            finite(y);
            memcpy(out+j*width,y.data(),sizeof y);
            calls[i]++;
        }
        barrier+=now()-t;
    }
    void stop() {
        Header h;
        h.kind=Stop;
        for (int s:fd) write_all(s,&h,sizeof h);
    }
};
} // namespace bmlx
