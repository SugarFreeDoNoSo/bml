#include "resident.hpp"
#include "greedy.hpp"
#include "coverage.hpp"
using namespace bmlx;

template<class F> void reject(F f) {
    try { f(); } catch (const std::runtime_error &) {return;}
    check(false,"accepted malformed data");
}

static void selection() {
    reject([]{kernel("avx2",false,false);});
    reject([]{kernel("avx512",true,false);});
    check(kernel("auto",false,false).maximum==portable_max,"portable fallback");
    std::vector<float> p(248320,-1.0f);
    for (int id:{17,1024,220031}) p[id]=3;
    p[202401]=4;
    for (const char *name:{"portable","avx2","avx512"}) {
        Kernel k;
        try {k=choose(name);} catch (const std::runtime_error &) {continue;}
        for (int n:{1,7,8,13,16,17,18,33,1025,248320}) {
            check(k.maximum(p.data(),n)==portable_max(p.data(),n),"argmax");
            for (int pos:{0,n-1}) {
                float old=p[pos];
                p[pos]=std::numeric_limits<float>::quiet_NaN();
                reject([&]{k.maximum(p.data(),n);});
                p[pos]=-std::numeric_limits<float>::infinity();
                reject([&]{k.maximum(p.data(),n);});
                p[pos]=old;
            }
        }
        volatile int sum=0;
        auto t=now();
        for (int i=0;i<500;i++) sum+=k.maximum(p.data(),int(p.size()));
        printf("SELECT isa=%s us=%.3f sum=%d\n",name,(now()-t)*2e3,sum);
        check(sum==500*202401,"winner");
    }
    int masked=0;
    check(greedy_token(p.data(),int(p.size()),true,masked,[](int i){return i==202401;})==17 &&
          masked==1,"masked tie");
}

static void reuse() {
    ggml_cpu_init();
    Vector x{},a{},b{};
    for (int i=0;i<width;i++) x[i]=std::sin(i*.01f);
    Expert e;
    for (unsigned k=0;k<3;++k) {
        auto &m=e[k];
        m.type=k==Gate?GGML_TYPE_Q4_K:GGML_TYPE_Q5_K;
        m.rows=nrows(k);
        auto cols=ncols(k);
        m.data.resize(m.rows*ggml_row_size(m.type,cols));
        std::vector<float> values(cols*m.rows);
        for (size_t i=0;i<values.size();i++) values[i]=std::sin(i*.013f)*.01f;
        check(ggml_quantize_chunk(m.type,values.data(),m.data.data(),0,m.rows,cols,nullptr)==m.data.size(),
              "packing");
    }
    Prepared s,t;
    s.ensure(GGML_TYPE_Q8_K,width,x.data());
    t.ensure(GGML_TYPE_Q8_K,width,x.data());
    s.ensure(GGML_TYPE_Q8_K,width,x.data());
    check(s.conversions==1 && !memcmp(s.bytes,t.bytes,ggml_row_size(GGML_TYPE_Q8_K,width)),"Q8_K reuse");
    s.ensure(GGML_TYPE_Q8_0,width,x.data());
    s.ensure(GGML_TYPE_Q8_0,hidden,x.data());
    check(s.conversions==3,"format or shape change");
    evaluate_mode(e,x.data(),a.data(),false);
    evaluate_mode(e,x.data(),b.data(),true);
    check(!memcmp(a.data(),b.data(),sizeof a),"shared input changed output");
    int pair[2];
    check(!socketpair(AF_UNIX,SOCK_STREAM,0,pair),"activation socket");
    write_all(pair[0],t.bytes,packed_bytes);
    Prepared decoded;
    read_packed(pair[1],decoded);
    evaluate_packed(e,decoded,b.data());
    check(!memcmp(a.data(),b.data(),sizeof a),"Q8_K output differs");
    e[Gate].type=GGML_TYPE_Q4_0;
    reject([&]{evaluate_packed(e,decoded,b.data());});
    e[Gate].type=GGML_TYPE_Q4_K;
    GroupBody group;
    Header h;
    h.kind=Group;
    h.type=packed_flag|1;
    h.size=sizeof(Slot)+packed_bytes-1;
    h.count=h.row=1;
    reject([&]{group.read(-1,h,0,0,true);});
    ++h.size;
    reject([&]{group.read(-1,h,0,0,false);});
    close(pair[0]);close(pair[1]);
    for (int i=0;i<6;++i) {
        double start=now();
        for (int j=0;j<200;j++) evaluate_mode(e,x.data(),b.data(),i%2);
        printf("GATE_UP repeat=%d reuse=%d us=%.3f\n",i/2,i%2,(now()-start)*5000);
    }
}

static void coverage() {
    for (auto mode:{Output::Full,Output::Auxiliary,Output::Selective}) {
        Coverage c;
        for (int len:{34,22}) for (int p=0;p<len;p+=8) {
            int n=std::min(8,len-p);
            int f=projections(mode,n,n+p==len);
            c.declare(n,f);
            for (int l=0;l<39;++l) c.consume(l,n);
            if (f) c.consume(39,f);
            c.finish();
        }
        check(c.observed[0]==56 && c.observed[39]==(mode==Output::Full?56:mode==Output::Auxiliary?8:2),
              "selective coverage");
        c.declare(2,1);
        c.consume(0,2);
        reject([&]{c.consume(0,2);});
        reject([&]{c.finish();});
    }
}

int main() {
    selection();
    coverage();
    reuse();
}
