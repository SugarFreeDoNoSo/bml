#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "l1.hpp"
#include <fstream>
#include <iostream>
#include <random>
using namespace bmlx;
// Fixed offsets from blk.0.ffn_{gate,up,down}_exps.weight for the pinned
// SHA-256 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634.
int main(int argc,char **argv)try{
    check(argc==2,"experts GGUF_SHARD_2");
    check(SetProcessAffinityMask(GetCurrentProcess(),1),"affinity");
    ggml_cpu_init();
    constexpr int N=64;
    std::ifstream in(argv[1],std::ios::binary);
    const int64_t start[]={41536,151036480,11822289472};
    std::vector<Expert> bank(N);
    for(unsigned k=0;k<3;++k){
        in.seekg(start[k]);
        for(auto &e:bank){
            auto &m=e[k];
            m.type=GGML_TYPE_Q4_K;m.rows=nrows(k);
            m.data.resize(ggml_row_size(m.type,ncols(k))*m.rows);
            check(m.data.size()==589824 && in.read((char*)m.data.data(),m.data.size()),"weights");
            check(ggml_validate_row_data(m.type,m.data.data(),m.data.size()),"invalid weights");
        }
    }
    using Pair=std::array<Vector,2>;
    std::vector<Pair> inputs(N),gold(N),outputs(N);
    std::mt19937 rng(226);
    for(int e=0;e<N;++e)for(int j=0;j<2;++j){
        auto &x=inputs[e][j];
        for(auto &f:x)f=(int(rng()%2001)-1000)*.001f;
        evaluate_mode(bank[e],x.data(),gold[e][j].data(),false);
    }
    std::vector<std::string> modes={"base","reuse"};
    for(auto s:{"4","8","12","16","24","32","48"})for(auto m:{"ggml","avx2"})
        modes.emplace_back(std::string(s)+"-"+m);
    for(int count:{1,2})for(int rep=0;rep<=7;++rep){
        std::shuffle(modes.begin(),modes.end(),rng);
        for(auto &name:modes){
            auto off=name.find('-');
            auto policy=off==name.npos?l1::Policy{}:l1::configure(name.substr(0,off).c_str(),name.substr(off+1).c_str(),"1");
            l1::Stats stats;
            double t=now();
            for(int e=0;e<N;++e){
                const float *x[]={inputs[e][0].data(),inputs[e][1].data()};
                float *y[]={outputs[e][0].data(),outputs[e][1].data()};
                if(policy.bytes)l1::evaluate_rows(policy,bank[e],x,y,count,stats);
                else for(int j=0;j<count;++j)evaluate_mode(bank[e],x[j],y[j],name=="reuse");
            }
            double dt=now()-t;
            for(int e=0;e<N;++e)check(!memcmp(outputs[e].data(),gold[e].data(),count*sizeof(Vector)),"parity");
            if(policy.bytes)check(stats.evaluations==count*N && stats.paired==(count==2?N:0),"coverage");
            std::cout<<"{\"rep\":"<<rep<<",\"rows\":"<<count<<",\"variant\":\""<<name<<"\",\"experts\":"<<N
                     <<",\"seconds\":"<<dt<<",\"us_per_eval\":"<<dt*1e6/(count*N)<<",\"bitwise\":true}"<<std::endl;
        }
    }
}catch(const std::exception &e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
