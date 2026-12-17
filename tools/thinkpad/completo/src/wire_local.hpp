#pragma once
// The local, little-endian subset of the BMLX v2 expert ABI. No sockets,
// external tensor types or backend. Keep the published expert files byte-identical.
#include "../../../qwen4/check.hpp"
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
namespace bmlx {
constexpr unsigned width=2048,hidden=512,layers=40,experts=256,top=8,nodes=16;
constexpr unsigned magic=0x584c4d42,version=2,bundle_limit=256u<<20;
enum Kind : unsigned { Gate=0, Up=1, Down=2, Bundle=8 };
struct Header {
    uint32_t tag=magic, ver=version, kind=0, key=0, type=0, row=0, count=0, size=0;
};
static_assert(sizeof(Header)==32);
inline unsigned owner(unsigned key){return key%nodes;}
}
