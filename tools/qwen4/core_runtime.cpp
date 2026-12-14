// BMLX-only reader. The pinned graph builder expects an opaque metadata ABI.
// The gguf.cpp object (including all parsing/serialization) is removed at link time.
#include "core_format.hpp"
#include <gguf.h>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <sys/stat.h>
#include <vector>

using image::require;
namespace {
struct Cursor {
    const unsigned char *p;
    size_t left;
    const unsigned char *take(size_t n) {
        require(n<=left,"short index");
        auto *s=p;
        p+=n;
        left-=n;
        return s;
    }
    template<class T> T number() {
        T v;
        memcpy(&v,take(sizeof v),sizeof v);
        return v;
    }
    std::string text() {
        auto n=number<uint32_t>();
        require(n<=(16u<<20),"string too long");
        return std::string(reinterpret_cast<const char *>(take(n)),n);
    }
};
struct Field {
    std::string key;
    gguf_type type;
    bool array;
    uint32_t count;
    std::vector<unsigned char> raw;
    std::vector<std::string> words;
    explicit Field(Cursor &in):key(in.text()) {
        auto code=in.number<uint32_t>();
        array=code & image::array_bit;
        code &= ~image::array_bit;
        require(code<GGUF_TYPE_COUNT && code!=GGUF_TYPE_ARRAY,"metadata type");
        type=gguf_type(code);
        count=in.number<uint32_t>();
        require((array || count==1) && count<=(1u<<23),"metadata count");
        if (type==GGUF_TYPE_STRING) {
            require(count<=in.left/4,"missing strings");
            for (uint32_t j=0;j<count;j++) words.push_back(in.text());
        } else {
            size_t n=count*image::element_bytes(type);
            auto *s=in.take(n);
            if (type==GGUF_TYPE_BOOL)
                for (size_t j=0;j<n;j++) require(s[j]<=1,"bad bool");
            raw.assign(s,s+n);
        }
    }
};
struct Tensor {
    std::string name;
    ggml_type type;
    int64_t ne[4];
    uint64_t offset,length;
    Tensor(Cursor &in,uint64_t &next):name(in.text()) {
        require(!name.empty() && name.size()<GGML_MAX_NAME && !image::routed(name) &&
                name.find('\0')==std::string::npos,"tensor name");
        auto code=in.number<uint32_t>();
        require(code<GGML_TYPE_COUNT,"tensor type");
        type=ggml_type(code);
        uint64_t size=1;
        for (auto &d:ne) {
            d=in.number<int64_t>();
            require(d>0 && uint64_t(d)<=(1ull<<40)/size,"tensor shape");
            size*=d;
        }
        offset=in.number<uint64_t>();
        length=in.number<uint64_t>();
        auto block=ggml_blck_size(type);
        require(block>0 && ne[0]%block==0 && offset==next && length &&
                length<=image::max_file-next &&
                length==ggml_row_size(type,ne[0])*ne[1]*ne[2]*ne[3],"tensor bounds");
        next=image::align(next+length);
    }
};
} // namespace

struct gguf_context {
    std::vector<Field> fields;
    std::vector<Tensor> tensors;
    uint64_t data;
};

gguf_context *bmlx_read_core(const char *path,ggml_context **out) {
    using namespace image;
    const char *id=std::getenv("BMLX_S3_MANIFEST_SHA256");
    std::unique_ptr<FILE,decltype(&fclose)> file(fopen(path,"rb"),fclose);
    Header h{};
    struct stat st{};
    require(file && !fstat(fileno(file.get()),&st) && fread(&h,sizeof h,1,file.get())==1 &&
            !memcmp(h.tag,signature,8) && h.keys && h.keys<=65536 && h.tensors && h.tensors<=65536 &&
            h.data>=page && h.data<=max_index && h.data%page==0 && h.data<h.size &&
            h.size==uint64_t(st.st_size) && h.size<=max_file,"invalid BMLX image");
    require(id && digest(id) && !memcmp(id,h.manifest,64),"expert bank mismatch");
    std::vector<unsigned char> index(h.data-sizeof h);
    require(fread(index.data(),1,index.size(),file.get())==index.size(),"truncated BMLX index");
    Cursor in{index.data(),index.size()};
    auto m=std::make_unique<gguf_context>();
    m->data=h.data;
    std::set<std::string> keys,names;
    for (unsigned i=0;i<h.keys;i++) {
        m->fields.emplace_back(in);
        const auto &k=m->fields.back().key;
        require(!k.empty() && k.find('\0')==std::string::npos && keys.insert(k).second,"invalid key");
    }
    auto arch=gguf_find_key(m.get(),"general.architecture");
    require(arch>=0 && gguf_get_kv_type(m.get(),arch)==GGUF_TYPE_STRING &&
            m->fields[arch].words.at(0)=="qwen4exp","architecture");
    uint64_t next=0;
    for (unsigned i=0;i<h.tensors;i++) {
        m->tensors.emplace_back(in,next);
        require(names.insert(m->tensors.back().name).second,"duplicate tensor");
    }
    require(h.data+next==h.size && in.left<page,"incorrect BMLX extent");
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead()*(h.tensors+1),nullptr,true}),ggml_free);
    require(bool(ctx),"allocate descriptors");
    for (auto &t:m->tensors)
        ggml_set_name(ggml_new_tensor(ctx.get(),t.type,4,t.ne),t.name.c_str());
    *out=ctx.release();
    return m.release();
}

using Meta=const gguf_context *;
void gguf_free(gguf_context *m) { delete m; }
uint32_t gguf_get_version(Meta) { return 1; }
size_t gguf_get_alignment(Meta) { return image::page; }
size_t gguf_get_data_offset(Meta m) { return m->data; }
int64_t gguf_get_n_kv(Meta m) { return m->fields.size(); }
int64_t gguf_find_key(Meta m,const char *k) {
    for (size_t i=0;i<m->fields.size();i++) if (m->fields[i].key==k) return i;
    return -1;
}
const char *gguf_type_name(gguf_type type) {
    static const char *names[]={"u8","i8","u16","i16","u32","i32","f32","bool","str","array","u64","i64","f64"};
    return unsigned(type)<std::size(names)?names[type]:"invalid";
}
const char *gguf_get_key(Meta m,int64_t i) { return m->fields.at(i).key.c_str(); }
gguf_type gguf_get_kv_type(Meta m,int64_t i) {
    auto &f=m->fields.at(i);
    return f.array?GGUF_TYPE_ARRAY:f.type;
}
gguf_type gguf_get_arr_type(Meta m,int64_t i) { return m->fields.at(i).type; }
size_t gguf_get_arr_n(Meta m,int64_t i) { return m->fields.at(i).count; }
const void *gguf_get_arr_data(Meta m,int64_t i) { return m->fields.at(i).raw.data(); }
const void *gguf_get_val_data(Meta m,int64_t i) { return m->fields.at(i).raw.data(); }
const char *gguf_get_arr_str(Meta m,int64_t i,size_t j) { return m->fields.at(i).words.at(j).c_str(); }
const char *gguf_get_val_str(Meta m,int64_t i) { return gguf_get_arr_str(m,i,0); }
#define SCALAR(name,T,code) T gguf_get_val_##name(Meta m,int64_t i) { \
    require(gguf_get_kv_type(m,i)==GGUF_TYPE_##code,"scalar type"); \
    T value; memcpy(&value,gguf_get_val_data(m,i),sizeof(T)); return value; }
SCALAR(u8,uint8_t,UINT8)
SCALAR(i8,int8_t,INT8)
SCALAR(u16,uint16_t,UINT16)
SCALAR(i16,int16_t,INT16)
SCALAR(u32,uint32_t,UINT32)
SCALAR(i32,int32_t,INT32)
SCALAR(u64,uint64_t,UINT64)
SCALAR(i64,int64_t,INT64)
SCALAR(f32,float,FLOAT32)
SCALAR(f64,double,FLOAT64)
SCALAR(bool,bool,BOOL)
#undef SCALAR
int64_t gguf_get_n_tensors(Meta m) { return m->tensors.size(); }
int64_t gguf_find_tensor(Meta m,const char *k) {
    for (size_t i=0;i<m->tensors.size();i++) if (m->tensors[i].name==k) return i;
    return -1;
}
size_t gguf_get_tensor_offset(Meta m,int64_t i) { return m->tensors.at(i).offset; }
const char *gguf_get_tensor_name(Meta m,int64_t i) { return m->tensors.at(i).name.c_str(); }
const int64_t *gguf_get_tensor_ne(Meta m,int64_t i) { return m->tensors.at(i).ne; }
ggml_type gguf_get_tensor_type(Meta m,int64_t i) { return m->tensors.at(i).type; }
size_t gguf_get_tensor_size(Meta m,int64_t i) { return m->tensors.at(i).length; }
