#pragma once
#include "plan.hpp"
#include "responses.hpp"
#include "coverage.hpp"
#ifndef BMLX_GRAPH_ONLY
#include <gguf.h>
#include <sys/mman.h>
#include <sys/stat.h>
#endif
#include <algorithm>
#include <memory>
#include <string>
#include <poll.h>

namespace bmlx {
// One reusable staging buffer per destination, released before decode.
struct WeightBundle {
    std::vector<unsigned char> data;
    unsigned count=0, emitted=0;
    size_t largest=0;
    std::string directory;

    void flush(int fd,unsigned node) {
        if (!count) return;
        Header h;
        h.kind=Bundle;
        h.key=node;
        h.count=count;
        h.size=data.size()-sizeof h;
        memcpy(data.data(),&h,sizeof h);
        if (directory.empty()) write_all(fd,data.data(),data.size());
        else {
            const auto path=directory+"/w"+std::to_string(node)+"-"+std::to_string(emitted)+".bmlx";
            auto *file=fopen(path.c_str(),"wbx");
            check(file,"new artifact file");
            const auto written=fwrite(data.data(),1,data.size(),file);
            check(fclose(file)==0 && written==data.size(),"artifact write");
        }
        largest=std::max(largest,data.size());
        ++emitted;
        data.clear();
        count=0;
    }
    void append(int fd,unsigned node,const unsigned char *p,size_t n,unsigned max=bundle_limit) {
        check(n>sizeof(Header) && n<=weight_limit && max<=bundle_limit &&
              n+sizeof(Header)<=max,"bundle capacity");
        if (data.size()+n>max) flush(fd,node);
        if (!count) {
            data.reserve(max);
            data.resize(sizeof(Header));
        }
        data.insert(data.end(),p,p+n);
        ++count;
    }
};

struct Cluster {
    std::array<int,nodes> fd;
    std::array<unsigned,nodes> calls{};
    std::array<uint64_t,nodes> bytes{};
    uint32_t sequence=0;
    double barrier=0;
    bool reuse=false, grouped=false;
    uint64_t requests=0;
    FILE *macros=nullptr;
    FILE *timeline=nullptr;
    void finish_timeline() {
        if (!timeline) return;
        check(fputs("COMPLETE\n",timeline)>=0 && !fclose(timeline),"timeline close");
        timeline=nullptr;
    }
    uint64_t avoided=0;
    FILE *sample=nullptr;
    unsigned cap=weight_limit;
    uint64_t frames_sent=0;
    bool cover=false, by_arrival=false, packed=false;
    Coverage coverage;
    std::vector<Expert> bank;
    bool local=false, bundled=false;
    std::string output, manifest;

    void configure() {
        packed=std::getenv("BMLX_Q8_INPUT")!=nullptr;
        by_arrival=std::getenv("BMLX_BY_ARRIVAL")!=nullptr;
        const auto *value=std::getenv("BMLX_WEIGHT_KIB");
        const std::string choice=value ? value : "1024";
        check(choice=="24" || choice=="256" || choice=="1024","invalid BMLX_WEIGHT_KIB");
        cap=1024*std::stoul(choice);
        if (sample) cap=limit; // archives and historical probes keep v2 framing
        const auto *bulk=std::getenv("BMLX_BUNDLE_MIB");
        if (bulk) {
            check(std::string(bulk)=="256" && !local && !sample && !macros &&
                  cap==weight_limit,"256 MiB bundles require TCP and 1024 KiB records");
            bundled=true;
        }
        if (auto *id=std::getenv("BMLX_S3_MANIFEST_SHA256")) {
            manifest=id;
            check(!local && !sample && !macros && !bundled && cap==weight_limit &&
                  manifest.size()==64 && manifest.find_first_not_of("0123456789abcdef")==std::string::npos,
                  "invalid S3 manifest or incompatible mode");
        }
        check(!packed || !manifest.empty(),"packed activation requires direct workers");
        if (local) {
            check(!sample && !macros,"sampling requires TCP");
            bank.resize(layers*experts);
        }
    }

    Cluster() { fd.fill(-1); }
    ~Cluster() { for (int s:fd) if (s>=0) close(s); }

#ifndef BMLX_GRAPH_ONLY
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
            hello.type=!manifest.empty();
            write_all(fd[i],&hello,sizeof hello);
            printf("JOIN %u\n",i);
        }
        close(server);
    }

    // Preserve native quantized rows. Records carry their own row coverage.
    void pack(unsigned key, unsigned kind, ggml_type type, const unsigned char *src,
              std::vector<unsigned char> &out) {
        const size_t stride=ggml_row_size(type,ncols(kind));
        const unsigned step=(cap-sizeof(Header))/stride;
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
            ++frames_sent;
            out.insert(out.end(),p,p+sizeof h);
            out.insert(out.end(),src+stride*row,src+stride*row+h.size);
        }
    }

    std::vector<std::shared_ptr<void>> source_files;
    void distribute(int nfiles, char **paths) {
        const bool mapped=getenv("BMLX_MMAP_REFERENCE");
        check(!mapped || local,"only the source adapter may map input weights");
        auto begin=now();
        std::array<std::array<bool,3>,layers> seen{};
        std::array<WeightBundle,nodes> bundles;
        for (auto &b:bundles) b.directory=output;
        unsigned tensors=0;
        for (int s=0;s<nfiles;s++) {
            std::unique_ptr<FILE,decltype(&fclose)> file(fopen(paths[s],"rb"),fclose);
            check(file!=nullptr,"GGUF open");
            size_t bound=0;
            const unsigned char *mapping=nullptr;
            if (mapped) {
                struct stat st{};
                check(!fstat(fileno(file.get()),&st) && st.st_size>0 && S_ISREG(st.st_mode),"reference extent");
                bound=st.st_size;
                void *ptr=mmap(nullptr,bound,PROT_READ,MAP_PRIVATE,fileno(file.get()),0);
                check(ptr!=MAP_FAILED,"reference mmap");
                source_files.emplace_back(ptr,[bound](void *p){munmap(p,bound);});
                mapping=static_cast<const unsigned char *>(ptr);
            }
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
                auto start=gguf_get_data_offset(g);
                auto offset=gguf_get_tensor_offset(g,id);
                if (mapped) check(start<=bound && offset<=bound-start &&
                                  size*experts<=bound-start-offset,"truncated mapped expert");
                else check(!fseeko(file.get(),start+offset,SEEK_SET),"seek");
                std::vector<unsigned char> data(sizeof(Header)+size),frames;
                auto *src=data.data()+sizeof(Header);
                for (unsigned e=0;e<experts;e++) {
                    if (!mapped) check(fread(src,1,size,file.get())==size,"short projection");
                    const unsigned key=layer*experts+e, node=owner(key);
                    if (local) {
                        const auto len=fused ? size/2 : size;
                        for (unsigned j=0;j<(fused?2u:1u);++j) {
                            auto &m=bank[key][k+j];
                            m.type=type;
                            m.rows=nrows(k+j);
                            if (mapped) m.mapped=mapping+start+offset+e*size+j*len;
                            else m.data.assign(src+j*len,src+(j+1)*len);
                        }
                        bytes[node]+=size;
                    } else if (!fused && !sample && !macros && data.size()<=cap) {
                        // Reserve the header before reading. No second payload copy.
                        Header h;
                        h.key=key;
                        h.kind=k;
                        h.type=type;
                        h.count=nrows(k);
                        h.size=size;
                        memcpy(data.data(),&h,sizeof h);
                        if (bundled) bundles[node].append(fd[node],node,data.data(),data.size());
                        else write_all(fd[node],data.data(),data.size());
                        bytes[node]+=data.size();
                        ++frames_sent;
                    } else {
                        frames.clear();
                        pack(key,k,type,src,frames);
                        if (fused) pack(key,Up,type,src+size/2,frames);
                        if (bundled) {
                            for (size_t at=0;at<frames.size();) {
                                Header h;
                                check(frames.size()-at>=sizeof h,"packed header");
                                memcpy(&h,frames.data()+at,sizeof h);
                                const auto length=sizeof h+h.size;
                                check(length<=frames.size()-at,"packed length");
                                bundles[node].append(fd[node],node,frames.data()+at,length);
                                at+=length;
                            }
                        } else write_all(fd[node],frames.data(),frames.size());
                        bytes[node]+=frames.size();
                    }
                }
                if (++tensors%10==1) printf("PACK %u %s %s %.3f\n",tensors,name,
                                             ggml_type_name(type),now()-begin);
            }
        }
        for (const auto &row:seen) for (bool ok:row) check(ok,"missing projection");
        uint64_t envelopes=0;
        size_t largest=0;
        if (bundled) {
            for (unsigned i=0;i<nodes;++i) {
                bundles[i].flush(fd[i],i);
                bytes[i]+=uint64_t(bundles[i].emitted)*sizeof(Header);
                envelopes+=bundles[i].emitted;
                largest=std::max(largest,bundles[i].largest);
            }
            printf("BUNDLES cap=%u count=%llu largest=%zu\n",bundle_limit,
                   (unsigned long long)envelopes,largest);
        }
        uint64_t total=0;
        for (auto size:bytes) total+=size;
        if (!output.empty()) {
            check(bundled && envelopes,"empty compile");
            printf("COMPILED nodes=%u records=%llu bytes=%llu seconds=%.6f\n",nodes,
                   (unsigned long long)frames_sent,(unsigned long long)total,now()-begin);
            return;
        }
        printf("TRANSFER mode=%s cap=%u frames=%llu payload=%llu\n",
               local?"shared":"tcp",local?0:cap,(unsigned long long)frames_sent,
               (unsigned long long)(total-(frames_sent+envelopes)*sizeof(Header)));
        if (local) {
            for (const auto &e:bank) for (unsigned k=0;k<3;++k)
                check(e[k].rows==nrows(k),"incomplete bank");
            printf("RESIDENT nodes=1 bytes=%llu seconds=%.4f\n",(unsigned long long)total,now()-begin);
            return;
        }
        await_workers(begin,false);
    }

#endif
    void load_s3() {
        // The launcher can start all downloads before graph restoration.
        check(!manifest.empty(),"missing manifest digest");
        auto begin=now();
        if (const char *early=std::getenv("BMLX_PRELOAD_START")) {
            const auto t=std::stod(early);
            check(t>0 && t<=begin && begin-t<3600,"invalid preload clock");
            begin=t;
        } else {
            for (int s:fd) write_all(s,manifest.data(),manifest.size());
        }
        await_workers(begin,true);
    }

    void await_workers(double begin,bool direct) {
        unsigned peak=0;
        uint64_t total=0,items=0,records=0;
        for (unsigned i=0;i<nodes;i++) {
            if (!direct) {
                Header h;
                h.kind=Ready;
                write_all(fd[i],&h,sizeof h);
            }
            auto ack=receive(fd[i]);
            check(ack.kind==Ready && ack.key==i && ack.count==layers*experts/nodes &&
                  ack.size==(direct?sizeof(LoadStats):0),"ack");
            check(ack.type==(1u|(packed?packed_flag:0u)),"worker thread count or codec");
            ack.type=1;
            if (direct) {
                LoadStats stats{};
                read_all(fd[i],&stats,sizeof stats);
                check(stats.objects && stats.records>=ack.count*3 && stats.bytes &&
                      stats.bytes<=uint64_t(stats.objects)*bundle_limit &&
                      stats.elapsed_us && stats.get_us<=stats.elapsed_us,"invalid load statistics");
                bytes[i]=stats.bytes;
                total+=stats.bytes;
                items+=stats.objects;
                records+=stats.records;
                printf("FETCH id=%u objects=%u bytes=%llu records=%u seconds=%.6f get_s=%.6f\n",
                       i,stats.objects,(unsigned long long)stats.bytes,stats.records,
                       stats.elapsed_us/1e6,stats.get_us/1e6);
            }
            printf("WORKER id=%u threads=%u experts=%u rss_kib=%u\n",i,ack.type,ack.count,ack.row);
            peak=std::max(peak,ack.row);
        }
        if (direct) {
            printf("S3 manifest=%s objects=%llu bytes=%llu coordinator_weight_bytes=0\n",
                   manifest.c_str(),(unsigned long long)items,(unsigned long long)total);
            printf("TRANSFER mode=s3 cap=%u frames=%llu payload=%llu\n",weight_limit,
                   (unsigned long long)records,(unsigned long long)(total-(items+records)*sizeof(Header)));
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
        const Plan plan(layer,n,router,router_stride);
        std::array<unsigned char,limit> packet;
        uint64_t sent=0;
        std::array<Prepared,group_rows> prepared;
        if (packed) for (unsigned r=0;r<n;r++) {
            auto x=static_cast<const unsigned char *>(inputs)+r*input_stride;
            prepared[r].ensure(GGML_TYPE_Q8_K,width,reinterpret_cast<const float *>(x));
            check(ggml_row_size(GGML_TYPE_Q8_K,width)==packed_bytes,"activation size");
        }
        for (unsigned w=0;w<plan.active;++w) {
            const unsigned i=plan.order[w];
            Header h;
            h.kind=Group;
            h.key=layer;
            h.row=base;
            h.count=plan.counts[i];
            h.size=h.count*sizeof(Slot);
            auto *data=packet.data()+sizeof h;
            memcpy(data,plan.jobs[i].data(),h.size);
            for (unsigned r=0;r<n;++r) if (plan.masks[i]&(1u<<r)) {
                const auto *src=packed?prepared[r].bytes:static_cast<const unsigned char *>(inputs)+r*input_stride;
                unsigned bytes=packed?packed_bytes:sizeof(Vector);
                memcpy(data+h.size,src,bytes);
                ++h.type;
                h.size+=bytes;
            }
            avoided+=h.count-h.type;
            if (packed) h.type|=packed_flag;
            memcpy(packet.data(),&h,sizeof h);
            write_all(fd[i],packet.data(),sizeof h+h.size);
            sent+=sizeof h+h.size;
            ++requests;
        }
        const double dispatched=timeline?now():0;
        if (by_arrival) {
            collect_ready(fd,plan,layer,base,out);
            for (unsigned i=0;i<nodes;i++) calls[i]+=plan.counts[i];
        } else for (unsigned i=0;i<nodes;++i) for (unsigned j=0;j<plan.counts[i];++j) {
            const Slot job=plan.jobs[i][j];
            const auto h=receive(fd[i]);
            validate_reply(h,layer*experts+job.expert,base+job.index);
            Vector y;
            read_all(fd[i],y.data(),sizeof y);
            finite(y);
            memcpy(out+job.index*width,y.data(),sizeof y);
            ++calls[i];
        }
        double end=now();
        barrier+=end-start;
        if (timeline)
            fprintf(timeline,"GROUP %u %u %u %u %u %llu %llu %.9f %.9f %.9f\n",
                    base,layer,n,plan.active,*std::max_element(plan.counts.begin(),plan.counts.end()),
                    (unsigned long long)sent,(unsigned long long)(n*top*sizeof(Reply)),start,dispatched,end);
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
        if (local) return;
        Header h;
        h.kind=Stop;
        for (int s:fd) write_all(s,&h,sizeof h);
    }
};
} // namespace bmlx
