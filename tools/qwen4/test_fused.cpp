#include "fused.hpp"
#include "fused_perf.hpp"
#include <random>
#include <thread>
using namespace bmlx;

template<class F> static void rejects(F f) {
    try {f();} catch(const std::runtime_error &) {return;}
    check(false,"missing rejection");
}

static void plans() {
    int32_t routes[8][top+2]{};
    for (unsigned mode=0;mode<3;mode++) {
        for (int r=0;r<8;r++) for (int j=0;j<top;j++)
            routes[r][j]=(r+j)%top+(mode==0?0:mode==1?r*top:r%3*top);
        for (unsigned cap:{2u,4u,8u}) for (unsigned nth:{1u,2u,3u,4u})
        for (unsigned rows=1;rows<=8;rows++) {
            unsigned visits[64]{},work[4]{},max_group=0;
            for (unsigned t=0;t<nth;t++) {
                unsigned local=0;
                work[t]=fused::schedule(routes,sizeof routes[0],rows,cap,t,nth,
                    [&](const fused::Group &g) {
                        check(g.n>=1 && g.n<=cap,"bad group");
                        max_group=std::max(max_group,g.n);
                        for (unsigned i=0;i<g.n;i++) {
                            auto s=g.slot[i];
                            check(s<rows*top && routes[s/top][s%top]==g.expert,"wrong slot");
                            visits[s]++;
                            local++;
                        }
                    });
                check(local==work[t],"work accounting");
            }
            for (unsigned i=0;i<64;i++) check(visits[i]==(i<rows*top?1u:0u),"slot coverage");
            check(*std::max_element(work,work+nth)-*std::min_element(work,work+nth)<=max_group,
                  "load balance");
            if (rows==8 && mode==0) check(max_group==cap,"grouping");
            if (rows==8 && mode==2) check(max_group==std::min(cap,3u),"nonadjacent routes");
        }
    }
    routes[0][0]=-1;
    rejects([&]{fused::schedule(routes,sizeof routes[0],1,2,0,1,[](auto &){});});
    rejects([]{fused::configure("3",nullptr);});
    rejects([]{fused::configure(nullptr,"1");});
    rejects([]{fused::configure("4","0");});
}

static void threaded(const Expert &e,const float **inputs) {
    // Non-contiguous router rows, a full window followed by a three-row tail.
    constexpr unsigned rows=11;
    std::vector<Expert> bank(14,e);
    for (unsigned i=1;i<bank.size();i++) {
        auto &data=bank[i][Down].data;
        std::rotate(data.begin(),data.begin()+i*288,data.end());
    }
    int32_t routes[rows][top+2]{};
    alignas(64) float features[rows][width+16]{};
    std::vector<float> reference(rows*top*width),result(reference.size());
    ggml_tensor x{},ids{};
    x.ne[2]=rows;
    x.nb[2]=sizeof features[0];
    x.data=features;
    ids.nb[1]=sizeof routes[0];
    ids.data=routes;
    for (unsigned r=0;r<rows;r++) {
        std::copy_n(inputs[r%8],width,features[r]);
        for (unsigned j=0;j<top;j++) {
            const int expert=int((j+r*3)%top+(r%3)*3);
            routes[r][j]=expert;
            evaluate_mode(bank[expert],features[r],reference.data()+(r*top+j)*width,false);
        }
    }
    for (unsigned cap:{2u,4u,8u}) for (bool serial:{true,false}) {
        std::fill(result.begin(),result.end(),NAN);
        fused::stats={};
        std::thread workers[4];
        unsigned calls[4]{};
        for (unsigned i=0;i<4;i++) workers[i]=std::thread([&,i]{
            calls[i]=fused::dispatch({cap,serial},bank.data(),&ids,&x,result.data(),i,4);
        });
        for (auto &t:workers) t.join();
        check(!memcmp(reference.data(),result.data(),result.size()*sizeof(float)),"threaded scatter");
        unsigned n=0,passes=0;
        for (unsigned i=0;i<4;i++) {
            n+=calls[i];
            passes+=fused::stats[i].passes;
        }
        check(n==rows*top && (serial?passes==n:passes<n),"dispatch accounting");
    }
    puts("FUSED_DISPATCH threads=4 rows=11 equal=1");
}

static void bench(const Expert &e,const float **x,float **y) {
    // Synthetic Q4_K bank. Rotate across 128 physical copies to constrain cache reuse.
    std::vector<Expert> bank(128,e);
    fused::CacheCounters counters;
    counters.start();
    for (unsigned n:{2u,4u,8u}) for (unsigned id=0;id<8;id++) {
        for (bool serial:{bool(id%2),!bool(id%2)}) {
            fused::Stats counts;
            const fused::Policy p{n,serial};
            const auto start=now();
            for (const auto &item:bank) fused::evaluate(p,item,x,y,n,counts);
            const double elapsed=now()-start;
            check(counts.passes==bank.size()*(serial?n:1),"bench coverage");
            printf("BENCH group=%u rep=%u serial=%d evals=%zu seconds=%.9f checksum=%a\n",
                   n,id,int(serial),bank.size()*n,elapsed,double(y[n-1][0]));
        }
    }
    counters.finish();
}

int main(int argc,char **argv) {
    ggml_cpu_init();
    plans();
    if (!l1::supported_isa(false)) {
        rejects([]{fused::configure("2",nullptr);});
        puts("FUSED_TEST skipped=unsupported_cpu");
        return 0;
    }
    std::mt19937 gen(20261214);
    auto sample=[&](){return (int(gen()%2001)-1000)*.0001f;};
    Vector input[8],reference[8],candidate[8];
    const float *x[8];
    float *y[8];
    for (unsigned i=0;i<8;i++) {
        std::generate(input[i].begin(),input[i].end(),sample);
        input[i][i]=i%2?-1.f:1.f;
        x[i]=input[i].data();
        y[i]=candidate[i].data();
    }
    for (bool mixed:{false,true}) {
        Expert e;
        for (unsigned k=0;k<3;k++) {
            auto &m=e[k];
            m.type=mixed && k==Up?GGML_TYPE_Q5_K:GGML_TYPE_Q4_K;
            m.rows=nrows(k);
            auto cols=ncols(k);
            m.data.resize(m.rows*ggml_row_size(m.type,cols));
            std::vector<float> values(cols*m.rows);
            std::generate(values.begin(),values.end(),sample);
            check(ggml_quantize_chunk(m.type,values.data(),m.data.data(),0,m.rows,cols,nullptr)
                  ==m.data.size(),"packing");
        }
        for (int i=0;i<8;i++) evaluate_mode(e,x[i],reference[i].data(),false);
        for (unsigned n=1;n<=8;n++) for (bool serial:{false,true}) {
            for (auto &v:candidate) v.fill(NAN);
            fused::Stats s;
            fused::evaluate({8,serial},e,x,y,n,s);
            const bool shared=!mixed && !serial && n>1;
            check(s.groups[n]==1 && s.fused==(shared?n:0) && s.passes==(shared?1:n),"counters");
            for (unsigned i=0;i<n;i++) check(!memcmp(y[i],reference[i].data(),sizeof(Vector)),
                                             "fused expert parity");
            for (unsigned i=n;i<8;i++) check(std::isnan(y[i][0]),"out-of-group write");
        }
        printf("FUSED_TEST mixed=%d sizes=8 equal=1\n",int(mixed));
        if (!mixed) threaded(e,x);
        if (!mixed && argc==2 && !strcmp(argv[1],"--bench")) bench(e,x,y);
    }
}
