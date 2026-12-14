#include "l1.hpp"
#include <algorithm>
#include <random>
using namespace bmlx;
using namespace bmlx::l1;

template<class F> static void rejects(F f) {
    try {f();} catch(const std::runtime_error &) {return;}
    check(false,"missing rejection");
}
int main() {
    ggml_cpu_init();
    rejects([]{configure("5","ggml",nullptr);});
    rejects([]{configure("4","avx",nullptr);});
    rejects([]{configure(nullptr,"avx2","1");});
    rejects([]{tile_rows(8,16);});
    check(tile_rows(16*1024,1152)==14,"whole rows");
    int32_t a[]={0,1,2,3,4,5,6,7}, b[]={7,9,2,11,8,13,14,0};
    for (unsigned threads:{1u,2u,4u}) for (int count:{1,2}) for (bool paired:{false,true}) {
        int visits[16]={},calls=0,shared=0;
        for (unsigned t=0;t<threads;++t) calls+=schedule(a,count==2?b:nullptr,paired,t,threads,
            [&](int e,int i,int j) {
                check(e==(i<8?a[i]:b[i-8]),"slot owner");
                ++visits[i];
                if (j>=0) {check(e==b[j-8],"partner");++visits[j];++shared;}
            });
        for (int i=0;i<16;++i) check(visits[i]==int(i<8*count),"duplicate or missing slot");
        check(calls==count*8 && shared==(paired && count==2?3:0),"pair count");
    }
    std::mt19937 gen(20261214);
    auto sample=[&](){return (int(gen()%2001)-1000)*.0001f;};
    Vector input[2],reference[2],candidate[2];
    const float *x[]={input[0].data(),input[1].data()};
    float *y[]={candidate[0].data(),candidate[1].data()};
    for (auto &v:input) std::generate(v.begin(),v.end(),sample);
    for (bool mixed:{false,true}) {
        Expert e;
        for (unsigned k=0;k<3;++k) {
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
        for (int i=0;i<2;++i) evaluate_mode(e,x[i],reference[i].data(),false);
        for (std::string name:{"ggml","avx2","avx512"}) {
            if (name!="ggml" && !supported_isa(name=="avx512")) {
                rejects([&]{select_dot(name);});
                continue;
            }
            for (auto size:{"4","8","12","16","24","32","48"}) {
                Policy p=configure(size,name.c_str(),"1");
                Stats s;
                for (unsigned count:{1u,2u}) {
                    for (auto &v:candidate) v.fill(NAN);
                    evaluate_rows(p,e,x,y,count,s);
                    for (unsigned i=0;i<count;i++)
                        check(!memcmp(y[i],reference[i].data(),sizeof(Vector)),"expert parity");
                }
                check(s.evaluations==3 && s.paired==1 && s.simd_rows+s.ggml_rows==3*(width+2*hidden),
                      "evaluation count");
            }
            printf("L1_TEST dot=%s mixed=%d equal=1 sizes=7\n",name.c_str(),int(mixed));
        }
    }
}
