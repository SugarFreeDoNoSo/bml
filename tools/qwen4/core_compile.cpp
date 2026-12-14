// The input adapter is built only into the offline compiler.
#include "core_format.hpp"
#include <gguf.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <set>
#include <vector>
#include <unistd.h>

namespace {
using namespace image;
struct Index {
    std::vector<unsigned char> data;
    void put(const void *src,size_t n) {
        require(n<=max_index-data.size(),"index too large");
        if (!n) return;
        auto p=static_cast<const unsigned char *>(src);
        data.insert(data.end(),p,p+n);
    }
    template<class T> void number(T v) { put(&v,sizeof v); }
    void text(const char *s) {
        size_t n=strlen(s);
        require(n<=(16u<<20),"string too large");
        number<uint32_t>(n);
        put(s,n);
    }
    void field(const gguf_context *ctx,int64_t key) {
        text(gguf_get_key(ctx,key));
        auto type=gguf_get_kv_type(ctx,key);
        const bool many=type==GGUF_TYPE_ARRAY;
        if (many) type=gguf_get_arr_type(ctx,key);
        const size_t n=many ? gguf_get_arr_n(ctx,key) : 1;
        require(n<=(1u<<23),"metadata array too large");
        number<uint32_t>(unsigned(type)|(many?array_bit:0));
        number<uint32_t>(n);
        if (type==GGUF_TYPE_STRING) {
            for (size_t i=0;i<n;i++)
                text(many?gguf_get_arr_str(ctx,key,i):gguf_get_val_str(ctx,key));
        } else if (n) {
            put(many?gguf_get_arr_data(ctx,key):gguf_get_val_data(ctx,key),n*element_bytes(type));
        }
    }
};
struct Source {
    const char *path;
    uint64_t from,length,to;
};
using File=std::unique_ptr<FILE,decltype(&fclose)>;
void write_bytes(FILE *f,const void *buf,size_t n) {
    require(fwrite(buf,1,n,f)==n,"write graph");
}
}

int main(int argc,char **argv) try {
    using namespace image;
    const auto start=std::chrono::steady_clock::now();
    require(argc==6 && digest(argv[2]),"usage: bmlx-core-compile OUTPUT MANIFEST_SHA256 SHARD1 SHARD2 SHARD3");
    Header h{};
    memcpy(h.tag,signature,sizeof h.tag);
    memcpy(h.manifest,argv[2],sizeof h.manifest);
    Index index;
    std::set<std::string> names;
    std::vector<Source> sources;
    uint64_t payload=0,remote=0,cursor=0;
    for (int i=3;i<argc;++i) {
        std::unique_ptr<gguf_context,decltype(&gguf_free)> ctx(
            gguf_init_from_file(argv[i],{true,nullptr}),gguf_free);
        auto *g=ctx.get();
        require(g,"invalid input shard");
        if (i==3) {
            const auto arch=gguf_find_key(g,"general.architecture");
            require(arch>=0 && std::string(gguf_get_val_str(g,arch))=="qwen4exp","not Qwen4Exp");
            for (int64_t j=0;j<gguf_get_n_kv(g);++j) {
                if (std::string(gguf_get_key(g,j)).rfind("split.",0)==0) continue;
                index.field(g,j);
                ++h.keys;
            }
        }
        for (int64_t j=0;j<gguf_get_n_tensors(g);++j) {
            const char *name=gguf_get_tensor_name(g,j);
            require(names.insert(name).second,"duplicate tensor");
            const auto size=gguf_get_tensor_size(g,j);
            if (routed(name)) { remote+=size; continue; }
            require(size && size<=max_file-cursor,"graph size");
            index.text(name);
            index.number<uint32_t>(gguf_get_tensor_type(g,j));
            index.put(gguf_get_tensor_ne(g,j),4*sizeof(int64_t));
            index.number<uint64_t>(cursor);
            index.number<uint64_t>(size);
            sources.push_back({argv[i],gguf_get_data_offset(g)+gguf_get_tensor_offset(g,j),size,cursor});
            cursor=align(cursor+size);
            payload+=size;
        }
    }
    require(remote==18119393280ull && !sources.empty(),"wrong expert bank");
    h.tensors=sources.size();
    h.data=align(sizeof h+index.data.size());
    h.size=h.data+cursor;
    require(h.data<=max_index && h.size<=max_file,"image overflow");
    File out(fopen(argv[1],"wbx"),fclose);
    require(bool(out),"create new output");
    write_bytes(out.get(),&h,sizeof h);
    write_bytes(out.get(),index.data.data(),index.data.size());
    File in(nullptr,fclose);
    const char *path=nullptr;
    std::vector<unsigned char> buf(4u<<20);
    for (const auto &s:sources) {
        if (path!=s.path) {
            path=s.path;
            in.reset(fopen(path,"rb"));
        }
        require(in && !fseeko(in.get(),s.from,SEEK_SET) &&
                !fseeko(out.get(),h.data+s.to,SEEK_SET),"seek graph");
        for (uint64_t n=s.length;n;) {
            auto take=std::min<uint64_t>(buf.size(),n);
            require(fread(buf.data(),1,take,in.get())==take,"truncated tensor");
            write_bytes(out.get(),buf.data(),take);
            n-=take;
        }
    }
    require(!fflush(out.get()) && !ftruncate(fileno(out.get()),h.size) &&
            !fsync(fileno(out.get())) && !fclose(out.release()),"commit graph");
    printf("GRAPH tensors=%u keys=%u payload=%llu expert_bytes=%llu bytes=%llu seconds=%.6f\n",
           h.tensors,h.keys,(unsigned long long)payload,(unsigned long long)remote,
           (unsigned long long)h.size,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"bmlx-core-compile: %s\n",e.what());
    return 2;
}
