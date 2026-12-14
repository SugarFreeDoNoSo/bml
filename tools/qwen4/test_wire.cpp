#include "cluster.hpp"
#include <thread>
using namespace bmlx;

template<class F> void rejected(F operation) {
    try { operation(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error("invalid record accepted");
}

int main() {
    Cluster c;
    int pair[2];
    check(socketpair(AF_UNIX,SOCK_STREAM,0,pair)==0,"socketpair");
    for (unsigned k=Gate;k<=Down;k++) {
        const auto t=GGML_TYPE_Q4_K;
        const size_t bytes=ggml_row_size(t,ncols(k))*nrows(k);
        std::vector<unsigned char> data(bytes),frames;
        for (size_t j=0;j<bytes;j++) data[j]=j%251;
        c.pack(24,k,t,data.data(),frames);
        std::thread sender([&]{write_all(pair[0],frames.data(),frames.size());});
        Matrix m;
        Header last;
        while (m.rows<nrows(k)) {
            last=receive(pair[1]);
            check(last.kind==k && last.key==24 && last.size+sizeof last<=limit,"frame");
            m.append(last,pair[1]);
        }
        sender.join();
        check(m.data==data,"changed quantization");
        rejected([&]{m.append(last,pair[1]);});
        Matrix empty;
        rejected([&]{empty.append(last,pair[1]);});
    }
    Activation act;
    Vector values{};
    values[33]=1.25f;
    Header full,ref;
    full.kind=Eval;
    full.row=61;
    full.size=sizeof values;
    ref.kind=Reuse;
    ref.row=64;
    ref.count=61;
    rejected([&]{act.read(-1,ref);});
    write_all(pair[0],values.data(),sizeof values);
    act.read(pair[1],full);
    act.read(-1,ref);
    check(values==act.x,"activation changed");
    for (int i=0;i<4;++i) {
        Header bad=ref;
        if (i==0) bad.key=experts;
        if (i==1) bad.row=61+top;
        if (i==2) bad.count++;
        if (i==3) bad.size=sizeof values;
        rejected([&]{act.read(-1,bad);});
    }
    Header invalid;
    invalid.size=limit;
    write_all(pair[0],&invalid,sizeof invalid);
    rejected([&]{receive(pair[1]);});
    close(pair[0]);
    rejected([&]{receive(pair[1]);});
    close(pair[1]);
    puts("wire tests passed");
}
