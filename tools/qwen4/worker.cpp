#include "wire.hpp"
#include <sys/resource.h>
#include <fstream>
#include <string>
extern "C" void ggml_vec_swiglu_f32(int, float *, const float *, const float *);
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
    check(argc==2,"usage: bmlx-worker coordinator-ip");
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
    std::vector<std::array<Matrix,3>> bank(layers*experts/nodes);
    for (;;) {
        auto h=receive(fd);
        if (h.kind==Ready) break;
        check(h.key<layers*experts && owner(h.key)==hello.key && h.kind<=Down,"wrong shard");
        bank[h.key/nodes][h.kind].append(h,fd);
    }
    for (const auto &e:bank)
        for (unsigned k=0;k<3;k++) check(e[k].rows==nrows(k),"incomplete shard");
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    hello.type=thread_count();
    check(hello.type==1,"worker must use one thread");
    hello.count=bank.size();
    hello.row=usage.ru_maxrss;
    write_all(fd,&hello,sizeof hello);
    auto eval=[&](Header h,const Vector &x) {
        const auto &e=bank[h.key/nodes];
        Vector y;
        float gate[hidden],up[hidden],act[hidden];
        e[Gate].multiply(width,x.data(),gate);
        e[Up].multiply(width,x.data(),up);
        ggml_vec_swiglu_f32(hidden,act,gate,up);
        e[Down].multiply(hidden,act,y.data());
        finite(y);
        h.size=sizeof y;
        write_all(fd,&h,sizeof h);
        write_all(fd,y.data(),sizeof y);
    };
    GroupBody group;
    Activation activation;
    uint32_t last=0;
    for (;;) {
        Header h=receive(fd);
        if (h.kind==Stop) break;
        if (h.kind==Group) {
            activation.first=0;
            group.read(fd,h,hello.key,last);
            for (unsigned j=0;j<h.count;++j) {
                const auto job=group.jobs[j];
                Header reply;
                reply.kind=Eval;
                reply.key=h.key*experts+job.expert;
                reply.row=last=h.row+job.index;
                eval(reply,group.rows[job.index/top]);
            }
            continue;
        }
        check(h.key<layers*experts && owner(h.key)==hello.key && h.row>last,"bad dispatch");
        last=h.row;
        activation.read(fd,h);
        eval(h,activation.x);
    }
    check(thread_count()==1,"worker thread count changed");
    close(fd);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"worker: %s\n", e.what());
    return 2;
}
