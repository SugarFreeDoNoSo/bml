#include "cluster.hpp"
#include <thread>
using namespace bmlx;

template<class F> void rejected(F operation) {
    try { operation(); } catch (const std::runtime_error &) { return; }
    throw std::runtime_error("invalid record accepted");
}

// Exercise two rows with distinct strides and router orders over real sockets.
static void group_test() {
    Cluster c;
    constexpr int peers=4;
    std::array<std::thread,peers> workers;
    for (int i=0;i<peers;++i) {
        int pair[2];
        check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"group socket");
        c.fd[i]=pair[0];
        workers[i]=std::thread([i,fd=pair[1]]{
            GroupBody body;
            auto h=receive(fd);
            body.read(fd,h,i,0);
            check(h.count==4 && h.type==2,"unexpected group");
            for (unsigned j=0;j<h.count;++j) {
                auto slot=body.jobs[j];
                Header a;
                a.kind=Eval;
                a.key=h.key*experts+slot.expert;
                a.row=h.row+slot.index;
                a.size=sizeof(Vector);
                auto y=body.rows[slot.index/top];
                y[0]+=slot.expert;
                write_all(fd,&a,sizeof a);
                write_all(fd,y.data(),sizeof y);
            }
            close(fd);
        });
    }
    float x[2][width+8]{};
    int32_t ids[2][top+4]{};
    for (int r=0;r<2;r++) {
        x[r][0]=float(r*100);
        for (int j=0;j<top;j++) {
            int k=r?top-1-j:j;
            ids[r][j]=k%peers+nodes*(k/peers);
        }
    }
    std::vector<float> out(2*top*width);
    c.group(3,2,x,sizeof x[0],ids,sizeof ids[0],out.data());
    for (auto &w:workers) w.join();
    for (int j=0;j<2*top;j++)
        check(out[j*width]==x[j/top][0]+ids[j/top][j%top],"router order");
    check(c.sequence==16 && c.requests==4 && c.avoided==8,"accounting");
    GroupBody body;
    Header bad;
    bad.kind=Group;
    bad.row=1;
    bad.count=slots+1;
    bad.type=1;
    bad.size=bad.count*sizeof(Slot)+sizeof(Vector);
    rejected([&]{body.read(-1,bad,0,0);});
    int pair[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"bad group socket");
    bad.count=2;
    bad.size=2*sizeof(Slot)+sizeof(Vector);
    Slot duplicated[2]={{0,0},{0,0}};
    write_all(pair[0],duplicated,sizeof duplicated);
    rejected([&]{body.read(pair[1],bad,0,0);});
    close(pair[0]);
    close(pair[1]);
}

static void offline_test() {
    char path[]="/tmp/bmlx-test-XXXXXX";
    check(mkdtemp(path),"temp directory");
    WeightBundle b;
    b.directory=path;
    Header h;
    h.kind=Gate;
    h.count=1;
    h.type=GGML_TYPE_Q4_K;
    h.size=ggml_row_size(GGML_TYPE_Q4_K,width);
    std::vector<unsigned char> row(sizeof h+h.size,17);
    memcpy(row.data(),&h,sizeof h);
    b.append(-1,0,row.data(),row.size(),4096);
    b.flush(-1,0);
    const auto file=b.directory+"/w0-0.bmlx";
    FILE *f=fopen(file.c_str(),"rb");
    Header outer;
    std::vector<unsigned char> restored(row.size());
    check(f && fread(&outer,sizeof outer,1,f)==1 && outer.kind==Bundle &&
          outer.size==row.size() && outer.count==1 && outer.key==0 &&
          fread(restored.data(),1,restored.size(),f)==restored.size() && restored==row &&
          fgetc(f)==EOF && !fclose(f),"offline artifact");
    check(!unlink(file.c_str()) && !rmdir(path),"remove test files");
}

static void bundle_test() {
    int pair[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"bundle socket");
    WeightBundle b;
    Header h;
    h.kind=Gate;
    h.type=GGML_TYPE_Q4_K;
    h.count=1;
    h.size=ggml_row_size(GGML_TYPE_Q4_K,width);
    const size_t length=sizeof h+h.size;
    const unsigned cap=sizeof h+2*length;
    std::vector<unsigned char> record(length);
    for (unsigned i=0;i<3;i++) {
        h.row=i;
        memcpy(record.data(),&h,sizeof h);
        record[sizeof h]=i;
        b.append(pair[0],0,record.data(),length,cap);
    }
    b.flush(pair[0],0);
    check(b.emitted==2 && b.largest==cap,"bundle split");
    Matrix m;
    for (int i=0;i<2;i++) {
        const auto outer=receive(pair[1]);
        read_bundle(pair[1],outer,0,[&](Header part){m.append(part,pair[1]);});
    }
    check(m.rows==3 && m.data[2*h.size]==2,"bundle stream");
    Header outer;
    outer.kind=Bundle;
    outer.count=1;
    auto skip=[](Header){};
    outer.size=bundle_limit;
    write_all(pair[0],&outer,sizeof outer);
    rejected([&]{receive(pair[1]);});
    outer.size=length;
    rejected([&]{read_bundle(-1,outer,1,skip);});
    for (int i=0;i<4;++i) {
        Header bad=h;
        if (i==0) bad.kind=Bundle;
        if (i==1) bad.key=1;
        if (i==2) ++bad.size;
        if (i==3) --bad.size;
        write_all(pair[0],&bad,sizeof bad);
        rejected([&]{read_bundle(pair[1],outer,0,skip);});
    }
    close(pair[0]);
    rejected([&]{read_bundle(pair[1],outer,0,skip);});
    close(pair[1]);
}

int main() {
    offline_test();
    bundle_test();
    group_test();
    int32_t ids[top]={0,2,2,1,1,2,1,1};
    Plan plan(0,1,ids,sizeof ids);
    check(plan.active==3 && plan.order[0]==1 && plan.order[1]==2 &&
          plan.order[2]==0 && plan.jobs[1][0].index==3,"largest queue first");
    ids[0]=-1;
    rejected([&]{Plan bad(0,1,ids,sizeof ids);});
    Cluster c;
    int pair[2];
    check(socketpair(AF_UNIX,SOCK_STREAM,0,pair)==0,"socketpair");
    for (unsigned cap:{limit,256u*1024,weight_limit}) for (unsigned k=Gate;k<=Down;k++) {
        c.cap=cap;
        c.frames_sent=0;
        const auto t=GGML_TYPE_Q4_K;
        const size_t bytes=ggml_row_size(t,ncols(k))*nrows(k);
        std::vector<unsigned char> data(bytes),frames;
        for (size_t j=0;j<bytes;j++) data[j]=j%251;
        c.pack(24,k,t,data.data(),frames);
        check(c.frames_sent==(cap==limit?25u:cap==weight_limit?1u:3u),"fragment count");
        std::thread sender([&]{write_all(pair[0],frames.data(),frames.size());});
        Matrix m;
        Header last;
        while (m.rows<nrows(k)) {
            last=receive(pair[1]);
            check(last.kind==k && last.key==24 && last.size+sizeof last<=cap,"frame");
            m.append(last,pair[1]);
        }
        sender.join();
        check(m.data==data,"changed quantization");
        rejected([&]{m.append(last,pair[1]);});
        last.row=1;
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
    invalid.size=weight_limit;
    write_all(pair[0],&invalid,sizeof invalid);
    rejected([&]{receive(pair[1]);});
    invalid.kind=Eval;
    invalid.size=limit;
    write_all(pair[0],&invalid,sizeof invalid);
    rejected([&]{receive(pair[1]);});
    close(pair[0]);
    rejected([&]{receive(pair[1]);});
    close(pair[1]);
    puts("wire tests passed");
}
