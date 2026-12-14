#pragma once
// BMLX Q4 graph image. Linux x86-64, little endian, GGML type IDs from the pinned backend.
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace image {
constexpr uint64_t page=4096, max_index=128ull<<20, max_file=128ull<<30;
constexpr uint32_t array_bit=0x100;
constexpr char signature[]="BMLXQ4G1";
struct Header {
    char tag[8];
    uint32_t keys, tensors;
    uint64_t data, size;
    char manifest[64]; // SHA-256 hex, binds this graph to one compiled expert bank
};
static_assert(sizeof(Header)==96);
inline void require(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}
inline uint64_t align(uint64_t n) { return (n+page-1)&~(page-1); }
inline bool digest(const std::string &s) {
    return s.size()==64 && s.find_first_not_of("0123456789abcdef")==std::string::npos;
}
inline unsigned element_bytes(unsigned t) {
    // Metadata element codes use the backend's scalar ABI. Strings are length prefixed.
    constexpr unsigned sizes[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
    require(t<13 && sizes[t],"unsupported scalar");
    return sizes[t];
}
inline bool routed(const std::string &name) {
    auto start=name.find(".ffn_");
    if (name.rfind("blk.",0)!=0 || start==std::string::npos) return false;
    auto key=name.substr(start+1);
    return key=="ffn_down_exps.weight" || key=="ffn_gate_exps.weight" ||
           key=="ffn_up_exps.weight" || key=="ffn_gate_up_exps.weight";
}
} // namespace image
