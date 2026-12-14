#include "responses.hpp"
#include <sys/resource.h>
#include <fstream>
#include <string>
using namespace bmlx;

// Linux reports kernel threads for this process, not host CPU availability.
static unsigned thread_count() {
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status,line)) {
        if (line.rfind("Threads:",0)==0) return std::stoul(line.substr(8));
    }
    throw std::runtime_error("missing thread count");
}

int main(int argc,char **argv) try {
    check(argc==2 || argc==3,"usage: bmlx-worker coordinator-ip [local-loader-fd]");
    const bool direct=argc==3;
    ggml_cpu_init();
    sockaddr_in addr{};
    addr.sin_family=AF_INET;
    addr.sin_port=htons(port);
    check(inet_pton(AF_INET,argv[1],&addr.sin_addr)==1,"address");
    int fd=-1;
    for (int i=0;i<90;i++) {
        fd=tune(socket(AF_INET,SOCK_STREAM,0));
        if (!connect(fd,(sockaddr *)&addr,sizeof(addr))) break;
        close(fd);
        fd=-1;
        sleep(1);
    }
    check(fd>=0,"connection timeout");
    auto hello=receive(fd);
    check(hello.kind==Ready && hello.key<nodes && hello.count==nodes,"worker id");
    const bool packed=hello.type&packed_flag;
    hello.type&=~packed_flag;
    check((!packed || direct) && hello.type==unsigned(direct),"worker loading mode");
    const int source=direct?std::stoi(argv[2]):fd;
    LoadStats stats;
    double start=0;
    if (direct) {
        char digest[64];
        read_all(fd,digest,sizeof digest);
        start=now();
        write_all(source,&hello,sizeof hello);
        write_all(source,digest,sizeof digest);
    }
    std::vector<Expert> bank(layers*experts/nodes);
    auto load=[&](Header h) {
        check(h.key<layers*experts && owner(h.key)==hello.key && h.kind<=Down,"wrong shard");
        bank[h.key/nodes][h.kind].append(h,source);
    };
    for (;;) {
        auto h=receive(source);
        if (h.kind==Ready) {
            if (direct) {
                check(h.key==hello.key && h.count==stats.objects && h.size==sizeof(uint64_t) &&
                      !h.row && !h.type,"load receipt");
                read_all(source,&stats.get_us,sizeof stats.get_us);
                close(source);
            }
            break;
        }
        if (h.kind==Bundle) {
            read_bundle(source,h,hello.key,load);
            stats.bytes+=sizeof h+h.size;
            stats.records+=h.count;
            ++stats.objects;
        } else {
            check(!direct,"expected S3 bundle");
            load(h);
        }
    }
    for (const auto &e:bank)
        for (unsigned k=0;k<3;k++) check(e[k].rows==nrows(k),"incomplete shard");
    if (packed) for (const auto &e:bank) check(supports_packed(e),"mixed input codec");
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    hello.type=thread_count();
    check(hello.type==1,"worker must use one thread");
    if (packed) hello.type|=packed_flag;
    hello.count=bank.size();
    hello.row=usage.ru_maxrss;
    if (direct) {
        stats.elapsed_us=uint64_t((now()-start)*1e6);
        hello.size=sizeof stats;
    }
    write_all(fd,&hello,sizeof hello);
    if (direct) write_all(fd,&stats,sizeof stats);
    const auto *requested=std::getenv("BMLX_REPLY_GROUP");
    const unsigned flush=requested?std::stoul(requested):0;
    check(!flush || flush==1 || flush==2 || flush==4,"reply group");
    std::array<Reply,4> results;
    unsigned pending=0;
    FILE *trace=nullptr;
    if (auto *prefix=std::getenv("BMLX_WORKER_PROFILE")) {
        auto file=std::string(prefix)+"."+std::to_string(hello.key);
        trace=fopen(file.c_str(),"wx");
        check(trace,"cannot open worker profile");
    }
    const auto *max_trace=getenv("BMLX_WORKER_PROFILE_LIMIT");
    const auto limit_id=max_trace?std::stoul(max_trace):UINT32_MAX;
    auto eval=[&](Header h,const Vector &x,bool final,Prepared *input=nullptr) {
        if (trace && h.row>limit_id) {
            check(fputs("COMPLETE\n",trace)>=0 && !fclose(trace),"partial worker profile");
            trace=nullptr;
        }
        auto &result=results[pending++];
        auto begin=trace?now():0;
        if (input) evaluate_packed(bank[h.key/nodes],*input,result.values.data());
        else evaluate(bank[h.key/nodes],x.data(),result.values.data());
        auto compute=trace?now():0;
        h.size=sizeof(Vector);
        result.header=h;
        if (!flush) {
            write_all(fd,&h,sizeof h);
            write_all(fd,result.values.data(),sizeof(Vector));
            pending=0;
        } else if (pending==flush || final) {
            send_results(fd,results.data(),pending);
            pending=0;
        }
        if (trace) {
            getrusage(RUSAGE_SELF,&usage);
            fprintf(trace,"EVAL %u %u %u %.9f %.9f %.9f %ld %ld %ld %.6f\n",hello.key,h.row,h.key,
                    begin,compute,now(),usage.ru_minflt,usage.ru_majflt,usage.ru_maxrss,
                    usage.ru_utime.tv_sec+usage.ru_stime.tv_sec+
                    1.e-6*(usage.ru_utime.tv_usec+usage.ru_stime.tv_usec));
        }
    };
    GroupBody group;
    Activation activation;
    uint32_t last=0;
    for (;;) {
        Header h=receive(fd);
        if (h.kind==Stop) break;
        if (h.kind==Group) {
            activation.first=0;
            group.read(fd,h,hello.key,last,packed);
            for (unsigned j=0;j<h.count;++j) {
                const auto job=group.jobs[j];
                Header reply;
                reply.kind=Eval;
                reply.key=h.key*experts+job.expert;
                reply.row=last=h.row+job.index;
                eval(reply,group.rows[job.index/top],j+1==h.count,
                     packed?&group.encoded[job.index/top]:nullptr);
            }
            continue;
        }
        check(!packed && h.key<layers*experts && owner(h.key)==hello.key && h.row>last,"bad dispatch");
        last=h.row;
        activation.read(fd,h);
        eval(h,activation.x,true);
    }
    check(!pending && thread_count()==1,"worker completion");
    if (trace) check(fputs("COMPLETE\n",trace)>=0 && !fclose(trace),"worker profile");
    close(fd);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"worker: %s\n", e.what());
    return 2;
}
