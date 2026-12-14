#include "responses.hpp"
#include "plan.hpp"
#include <limits>
#include <thread>
#include <string>
using namespace bmlx;
struct Pair {
    int fd[2];
    Pair() {check(!socketpair(AF_UNIX,SOCK_STREAM,0,fd),"socketpair");}
    ~Pair() { close(fd[0]); close(fd[1]); }
};

static void test(unsigned fault) {
    std::array<int,nodes> fd;
    std::array<Pair,2> pairs;
    fd.fill(-1);
    fd[0]=pairs[0].fd[1];
    fd[1]=pairs[1].fd[1];
    int router[top]={0,1,nodes,nodes+1,2*nodes,2*nodes+1,3*nodes,3*nodes+1};
    Plan plan(1,1,router,sizeof router);
    std::array<float,top*width> out{};
    std::array<Reply,top> packets{};
    for (int i=0;i<top;i++) {
        auto &v=packets[4*(i%2)+i/2];
        v.header.kind=Eval;
        v.header.key=experts+router[i];
        v.header.row=17+i;
        v.header.size=sizeof(Vector);
        v.values.fill(float(i+1));
    }
    if (fault==1) packets[0].header.row--;
    if (fault==2) packets[1]=packets[0];
    if (fault==3) packets[3].values[11]=std::numeric_limits<float>::infinity();
    send_results(pairs[1].fd[0],packets.data()+4,4);
    std::thread worker([&]{
        auto sock=pairs[0].fd[0];
        if (fault==4) {
            write_all(sock,packets.data(),64);
            shutdown(sock,SHUT_WR);
        } else if (fault!=5) {
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            send_results(sock,packets.data(),3);
            send_results(sock,packets.data()+3,1);
        }
    });
    bool failed=false;
    try {collect_ready(fd,plan,1,17,out.data(),fault==5?20:1000);}
    catch (const std::runtime_error &) {failed=true;}
    worker.join();
    check(failed==(fault!=0),"unexpected receive result");
    if (!failed) for (int i=0;i<top;i++) for(int j=0;j<width;j++) check(out[i*width+j]==i+1,"reply order");
}

int main() {
    for (unsigned i=0;i<=5;i++) test(i);
    for (unsigned group:{0,1,2,4}) {
        Pair pair;
        std::array<Reply,4> data{};
        constexpr int n=2000;
        int cap=4096;
        setsockopt(pair.fd[0],SOL_SOCKET,SO_SNDBUF,&cap,sizeof cap);
        auto start=now();
        std::thread receiver([&] {
            Reply r;
            for (int i=0;i<n;i++) {
                read_all(pair.fd[1],&r,sizeof r);
                check(r.header.row==unsigned(i) && r.values[0]==float(i),"partial write");
            }
        });
        for (int i=0;i<n;i++) {
            auto &r=data[group?i%group:0];
            r.header.row=i;
            r.header.size=sizeof(Vector);
            r.values[0]=float(i);
            if (!group) {
                write_all(pair.fd[0],&r.header,sizeof(Header));
                write_all(pair.fd[0],r.values.data(),sizeof(Vector));
            } else if ((i+1)%group==0) send_results(pair.fd[0],data.data(),group);
        }
        receiver.join();
        printf("WRITE group=%u rows=%d seconds=%.6f\n",group,n,now()-start);
    }
}
