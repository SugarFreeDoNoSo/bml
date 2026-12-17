// Windows port of the Qwen4 BMLX v2 offline bank writer. The GGUF input
// never goes through a model runtime. A layer is streamed one expert at a time.
#include "layout.hpp"
#include <gguf.h>
#include <memory>
#include <filesystem>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
namespace fs=std::filesystem;
using namespace ssd;
using File=std::unique_ptr<FILE,decltype(&fclose)>;
struct Tensor {FILE *f=nullptr; uint64_t pos=0,step=0;};
using Sources=std::array<std::array<Tensor,3>,layers>;
using Inputs=std::vector<File>;
static File create(const fs::path &path) {
    // MSVCRT does not accept fopen("wbx"). Retain exclusive file creation.
    const int fd=_wopen(path.c_str(),_O_BINARY|_O_WRONLY|_O_CREAT|_O_EXCL,_S_IREAD|_S_IWRITE);
    check(fd>=0,"cannot create a BMLX file");
    File file(_fdopen(fd,"wb"),fclose);
    if(!file)_close(fd);
    check(bool(file),"BMLX file stream");
    return file;
}

static void collect(const char *path,Inputs &in,Sources &t){
    in.emplace_back(fopen(path,"rb"),fclose);
    check(bool(in.back()),"GGUF open");
    const auto bound=fs::file_size(path);
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
        gguf_init_from_file(path,{true,nullptr}),gguf_free);
    auto *g=meta.get();check(g,"GGUF metadata");
    for(int64_t id=0;id<gguf_get_n_tensors(g);++id){
        int layer=-1;char label[64]{};
        if(sscanf(gguf_get_tensor_name(g,id),"blk.%d.%63s",&layer,label)!=2)continue;
        const std::string tag=label;
        const bool fused=tag=="ffn_gate_up_exps.weight";
        const unsigned k=(fused||tag=="ffn_gate_exps.weight")?Gate:
            tag=="ffn_up_exps.weight"?Up:tag=="ffn_down_exps.weight"?Down:Ready;
        if(k==Ready)continue;
        const unsigned factor=fused?2:1;
        const auto *shape=gguf_get_tensor_ne(g,id);
        const uint64_t base=gguf_get_data_offset(g),offset=gguf_get_tensor_offset(g,id);
        const uint64_t step=factor*matrix_bytes;
        check(layer>=0 && layer<layers && shape[0]==ncols(k) && shape[1]==nrows(k)*factor &&
          shape[2]==experts && shape[3]==1 && gguf_get_tensor_type(g,id)==GGML_TYPE_Q4_K &&
          step*experts==gguf_get_tensor_size(g,id) && base<=bound && offset<=bound-base &&
          step*experts<=bound-base-offset,"Qwen4 GGUF geometry");
        for(unsigned j=0;j<factor;++j){
            auto &src=t[layer][k+j];check(!src.f,"duplicate expert tensor");
            src={in.back().get(),base+offset+j*matrix_bytes,step};
        }
    }
}
static void read_matrix(const Tensor &t,unsigned e,Byte *out){
    check(t.f && !_fseeki64(t.f,t.pos+e*t.step,SEEK_SET) &&
          fread(out,1,matrix_bytes,t.f)==matrix_bytes,"GGUF projection read");
}
static void put(FILE *file,const void *data,size_t n){
    check(fwrite(data,1,n,file)==n,"BMLX write error");
}
static void finish(File &file){
    check(fclose(file.release())==0,"BMLX close error");
}
int main(int argc,char **argv)try{
    check(argc==5,"usage: bmlx-compile-win empty-dir gguf1 gguf2 gguf3");
    validate_abi();
    const fs::path dir=argv[1];
    check(fs::is_directory(dir) && fs::is_empty(dir),"expected empty staging directory");
    const double start=now();
    Sources src{};Inputs in;
    for(int j=2;j<argc;++j)collect(argv[j],in,src);
    for(auto &l:src)for(auto &t:l)check(t.f,"missing expert tensor");
    Plan plan{};geometry(plan);
    std::vector<Byte> data(3*matrix_bytes),packed(expert_bytes);
    for(unsigned group=0;group<per_part;group++){
        std::vector<File> files;
        for(unsigned node=0;node<parts;node++){
            const unsigned id=group*parts+node;
            files.push_back(create(dir/name(id)));
            const auto h=outer(id);put(files.back().get(),&h,sizeof h);
        }
        for(unsigned i=0;i<parts*per_bundle;++i){
            const unsigned key=group*parts*per_bundle+i,layer=key/experts,e=key%experts;
            for(unsigned k=0;k<3;++k)read_matrix(src[layer][k],e,data.data()+k*matrix_bytes);
            for(const auto &f:plan.schedule){
                const Header h=f.header(key);
                auto *where=packed.data()+f.data;
                std::memcpy(where-head,&h,sizeof h);
                std::memcpy(where,data.data()+f.kind*matrix_bytes+f.row*f.stride,h.size);
            }
            check(match_headers(plan,packed.data(),key),"invalid output record");
            auto &a=plan.address[key];a=locate(key);a.crc=crc_expert(packed.data());
            auto *dst=files[owner(key)].get();
            check(_ftelli64(dst)==a.offset,"BMLX address");
            put(dst,packed.data(),packed.size());
            if(e==experts-1){
                printf("LAYER %u/%d experts=%u elapsed=%.3f\n",layer+1,layers,key+1,now()-start);
                fflush(stdout);
            }
        }
        for(auto &f:files){check(_ftelli64(f.get())==bundle_bytes,"incomplete file");finish(f);}
    }
    validate_plan(plan);
    auto table=create(dir/"plan.l1");
    put(table.get(),&plan,sizeof plan);finish(table);
    printf("COMPILED bundles=%u matrices=%u records=%u tiles=%u weights=%llu seconds=%.3f\n",
        bundle_count,total*3,records*total,tiles*total,(unsigned long long)payload,now()-start);
    return 0;
}catch(const std::exception &err){fprintf(stderr,"BMLX: %s\n",err.what());return 1;}
