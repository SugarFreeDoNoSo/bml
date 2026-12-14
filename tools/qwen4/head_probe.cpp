// Isolated projection experiment, synthetic deterministic Q6_K weights.
// No sampling policy is changed in the full executable.
#include "wire.hpp"
#include "greedy.hpp"
#include <sys/resource.h>
#include <tuple>
using namespace bmlx;
constexpr int vocab=248320;
struct Shape {
    int batch, context, block;
    std::string isa;
    auto key() const {return std::tie(batch,context,block,isa);}
};

struct Scratch {
    Shape current{};
    std::vector<float> scores;
    int builds=0;
    void ensure(const Shape &s) {
        if (current.key()==s.key()) return;
        check(s.batch>0 && s.batch<=32 && s.context>=s.batch && s.context<=8192 &&
              s.block>0 && s.block<=vocab,"shape");
        choose(s.isa);
        std::vector<float>(size_t(s.block)*s.batch).swap(scores);
        current=s;
        ++builds;
    }
};

struct Best {
    int id=-1;
    float score=0;
    template<class Eog> void accept(int first,const float *data,int n,Kernel k,bool fixed,Eog eog) {
        int i=k.maximum(data,n);
        if (fixed && eog(first+i)) {
            i=-1;
            for (int j=0;j<n;++j)
                if (!eog(first+j) && (i<0 || data[j]>data[i])) i=j;
        }
        if (i>=0 && (id<0 || data[i]>score || (data[i]==score && first+i<id))) {
            id=first+i;
            score=data[i];
        }
    }
    int finish() const {check(id>=0,"no eligible tokens");return id;}
};
static void test() {
    Scratch scratch;
    for (Shape s:std::vector<Shape>{{1,512,16,"portable"},{1,512,16,"portable"},
                                   {2,512,16,"portable"},{2,1024,16,"portable"},
                                   {2,1024,16,"auto"},{2,1024,8,"auto"}}) scratch.ensure(s);
    check(scratch.builds==5,"stale scratch or unnecessary rebuild");
    const float a[]={2,3,6,10,4,6};
    const auto eog=[](int id){return id==3;};
    Best b;
    for (int i:{4,2,0}) b.accept(i,a+i,2,choose("portable"),true,eog);
    check(b.finish()==2,"global masked tie");
}
int main() {
    ggml_cpu_init();
    test();
    const auto type=GGML_TYPE_Q6_K;
    const auto *trait=ggml_get_type_traits_cpu(type);
    const auto stride=ggml_row_size(type,width);
    const auto dot=trait->vec_dot;
    Vector x{},row{};
    for (int j=0;j<width;++j) x[j]=std::sin(.07f*j);
    Prepared activation;
    activation.ensure(trait->vec_dot_type,width,x.data());
    std::vector<unsigned char> data(vocab*stride);
    for (int i=0;i<256;++i) {
        for (int j=0;j<width;++j) row[j]=std::cos(.015f*j+.025f*i);
        check(ggml_quantize_chunk(type,row.data(),data.data()+stride*i,0,1,width,nullptr)==stride,"Q6_K");
    }
    for (int i=256;i<vocab;i++) memcpy(data.data()+i*stride,data.data()+(i%256)*stride,stride);
    auto start=now();
    const size_t aligned=(stride+63)/64*64;
    std::vector<unsigned char> repacked(vocab*aligned);
    for (size_t i=0;i<vocab;++i) memcpy(repacked.data()+i*aligned,data.data()+i*stride,stride);
    const double packing=now()-start;
    printf("PACK stride=%zu padded=%zu bytes=%zu extra=%zu prepare_s=%.9f\n",
           stride,aligned,data.size(),repacked.size()-data.size(),packing);
    const auto k=choose("auto");
    std::vector<float> control(vocab),copy(vocab);
    const auto eog=[](int id){return id==1;};
    int reference=-1;
    Scratch scratch;
    for (int pass=0;pass<4;pass++) for (int variant:{0,1,2}) {
        int block=variant==0?vocab:4096;
        const auto *weights=variant==2?repacked.data():data.data();
        const auto pitch=variant==2?aligned:stride;
        double project=0,transfer=0,selection=0;
        start=now();
        scratch.ensure({1,512,block,k.name});
        const double prep=now()-start;
        Best global,natural;
        for (int i=0;i<vocab;i+=block) {
            int n=std::min(block,vocab-i);
            auto *p=scratch.scores.data();
            start=now();
            for (int j=0;j<n;j++)
                dot(width,p+j,0,weights+(i+j)*pitch,0,activation.bytes,0,1);
            project+=now()-start;
            if (!variant) {
                start=now();
                memcpy(copy.data()+i,p,n*sizeof(float));
                transfer+=now()-start;
                p=copy.data()+i;
                memcpy(control.data()+i,p,n*sizeof(float));
            } else check(!memcmp(control.data()+i,p,n*sizeof(float)),"projection mismatch");
            start=now();
            natural.accept(i,p,n,k,false,eog);
            global.accept(i,p,n,k,true,eog);
            selection+=now()-start;
        }
        if (!variant) reference=global.finish();
        check(global.finish()==reference,"winner mismatch");
        rusage u{};
        getrusage(RUSAGE_SELF,&u);
        printf("HEAD pass=%d variant=%d block=%d scratch=%zu isa=%s id=%d masked=%d "
               "project_s=%.9f copy_s=%.9f select_s=%.9f setup_s=%.9f rss_kib=%ld\n",
               pass,variant,block,scratch.scores.size()*sizeof(float),k.name,reference,
               int(eog(natural.finish())),project,transfer,selection,prep,u.ru_maxrss);
    }
}
