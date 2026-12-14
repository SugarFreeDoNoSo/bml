// Exercise the BMLX reader in isolation. No input model or GGUF library.
#include "core_format.hpp"
#include <gguf.h>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <vector>

gguf_context *bmlx_read_core(const char *,ggml_context **);
using namespace image;

int main(int argc,char **argv) {
    require(argc==2,"scratch file path required");
    std::vector<char> buf(2*page);
    Header h{};
    memcpy(h.tag,signature,8);
    std::string id(64,'a');
    memcpy(h.manifest,id.data(),64);
    setenv("BMLX_S3_MANIFEST_SHA256",id.c_str(),1);
    h.keys=2;
    h.tensors=1;
    h.data=page;
    h.size=buf.size();
    size_t pos=sizeof h;
    auto add=[&](auto n) {
        memcpy(buf.data()+pos,&n,sizeof n);
        pos+=sizeof n;
    };
    auto text=[&](std::string s) {
        add(uint32_t(s.size()));
        memcpy(buf.data()+pos,s.data(),s.size());
        pos+=s.size();
    };
    text("general.architecture");
    add(uint32_t(GGUF_TYPE_STRING));
    add(1u);
    text("qwen4exp");
    text("tokenizer.ggml.tokens");
    add(array_bit|GGUF_TYPE_STRING);
    add(2u);
    text("Hola");
    text("Chile");
    text("test.weight");
    add(uint32_t(GGML_TYPE_F32));
    for (int i=0;i<4;i++) add(int64_t(1));
    add(uint64_t(0));
    add(uint64_t(4));
    auto test=[&](bool expected) {
        memcpy(buf.data(),&h,sizeof h);
        std::ofstream(argv[1],std::ios::binary).write(buf.data(),buf.size());
        ggml_context *ctx=nullptr;
        gguf_context *m=nullptr;
        try {
            m=bmlx_read_core(argv[1],&ctx);
        } catch (const std::runtime_error &) {
            require(!expected && !ctx,"unexpected reader failure");
            return;
        }
        require(expected && ctx && ggml_get_tensor(ctx,"test.weight") &&
                gguf_get_arr_n(m,1)==2 && std::string(gguf_get_arr_str(m,1,1))=="Chile" &&
                gguf_get_tensor_size(m,0)==4,"BMLX fixture");
        ggml_free(ctx);
        gguf_free(m);
    };
    test(true);
    h.manifest[0]='b'; test(false); h.manifest[0]='a';
    memcpy(h.tag,"GGUF",4); test(false); memcpy(h.tag,signature,8);
    h.size--; test(false); h.size++;
    h.data++; test(false); h.data--;
    h.keys++; test(false); h.keys--;
    buf[pos-8]=3; test(false); buf[pos-8]=4;
    buf[pos-16]=1; test(false); buf[pos-16]=0;
    buf[pos-24]=0; test(false); buf[pos-24]=1;
    memset(buf.data()+sizeof h,255,4); test(false);
    puts("BMLX image tests passed");
}
