#pragma once
// Immutable BMLX v2 projection records. This plan is shared across 10,240 experts.
// All offsets are relative to the start of one expert unless otherwise stated.
#ifdef BMLX_STANDALONE
#include "../../completo/src/wire_local.hpp"
#else
#include "wire.hpp"
#endif
#include <cstdint>
#include <string>
#include <immintrin.h>

namespace ssd {
using namespace bmlx;
using Byte=unsigned char;
constexpr uint32_t q4_id=12;
constexpr unsigned tile=32768, parts=16, per_bundle=128, total=layers*experts;
constexpr unsigned bundle_count=total/per_bundle, per_part=bundle_count/parts;
static_assert(sizeof(void*)==8 && nodes==parts && total==10240 && bundle_count==80);
constexpr unsigned q4block=144, head=sizeof(Header), row_in=width/256*q4block, row_out=hidden/256*q4block;
constexpr unsigned dual=(tile/2-head)/row_in, single=(tile-head)/row_out;
constexpr unsigned pairs=(hidden+dual-1)/dual, downs=(width+single-1)/single;
constexpr unsigned records=2*pairs+downs, tiles=pairs+downs;
constexpr unsigned matrix_bytes=row_in*hidden;
constexpr unsigned expert_bytes=3*matrix_bytes+head*records;
constexpr unsigned bundle_bytes=head+per_bundle*expert_bytes;
constexpr uint64_t payload=uint64_t(total)*3*matrix_bytes;
static_assert(dual==14 && single==113 && records==93 && tiles==56);
static_assert(bundle_bytes<bundle_limit && expert_bytes%32==0);
static_assert(payload==18119393280ULL && row_out*width==matrix_bytes);
struct Fragment {
    uint32_t kind,row,rows,stride,data;
    Header header(unsigned key) const {
        Header h;
        h.key=key; h.type=q4_id; h.kind=kind;
        h.row=row; h.count=rows; h.size=rows*stride;
        return h;
    }
};
struct Address {uint32_t file,offset,bytes,crc;};
struct Plan {
    std::array<uint32_t,12> label;
    std::array<Fragment,records> schedule;
    std::array<Address,total> address;
};
static_assert(sizeof(Plan)==48+20*records+16*total);
inline std::string name(unsigned id) {
    return "w"+std::to_string(id%parts)+"-"+std::to_string(id/parts)+".bmlx";
}
inline Header outer(unsigned id){
    Header h; h.kind=Bundle; h.key=id%parts; h.count=records*per_bundle;
    h.size=bundle_bytes-head;return h;
}
inline Address locate(unsigned key){
    return { (key/(per_bundle*parts))*parts+owner(key),
             head+((key/parts)%per_bundle)*expert_bytes,expert_bytes,0 };
}
inline void geometry(Plan &p){
    p.label={magic,version,1,tile,parts,per_bundle,total,records,tiles,expert_bytes,bundle_bytes,q4_id};
    unsigned n=0,cursor=0;
    auto append=[&](unsigned k,unsigned row,unsigned count,unsigned stride){
        p.schedule.at(n++)={k,row,count,stride,cursor+head};
        cursor+=head+count*stride;
    };
    for(unsigned j=0;j<hidden;j+=dual){
        unsigned r=std::min(dual,hidden-j);
        append(Gate,j,r,row_in);
        append(Up,j,r,row_in);
    }
    for(unsigned j=0;j<width;j+=single)append(Down,j,std::min(single,width-j),row_out);
    check(n==records && cursor==expert_bytes,"BMLX layout");
}
inline void validate_plan(const Plan &p){
    Plan ref{}; geometry(ref);
    check(p.label==ref.label &&
        !memcmp(p.schedule.data(),ref.schedule.data(),sizeof p.schedule),"Plan L1 no válido.");
    for(unsigned k=0;k<total;++k){
        auto a=locate(k);a.crc=p.address[k].crc;
        check(!memcmp(&a,&p.address[k],sizeof a),"Índice de experto no válido.");
    }
}
inline void validate_abi(){
#ifndef BMLX_STANDALONE
    static_assert(q4_id==GGML_TYPE_Q4_K);
    check(ggml_row_size(GGML_TYPE_Q4_K,width)==row_in &&
          ggml_row_size(GGML_TYPE_Q4_K,hidden)==row_out &&
          ggml_row_size(GGML_TYPE_Q8_K,width)==2336 &&
          ggml_row_size(GGML_TYPE_Q8_K,hidden)==584,"GGML Q4_K / Q8_K incompatible.");
#endif
    check(__builtin_cpu_supports("sse4.2"),"Se requiere CRC32C por hardware.");
}
// CRC32C on first use, over the headers as well as the original Q4_K bytes.
// The complete package is sealed and verified with SHA-256 separately.
__attribute__((target("sse4.2")))
inline uint32_t crc_expert(const Byte *p){
    uint64_t h=0xffffffffu;
    for(size_t j=0;j<expert_bytes;j+=8){
        uint64_t word;std::memcpy(&word,p+j,8);
        h=_mm_crc32_u64(h,word);
    }
    return uint32_t(h)^0xffffffffu;
}
inline bool match_headers(const Plan &plan,const Byte *block,unsigned k){
    for(const auto &f:plan.schedule){
        const Header h=f.header(k);
        if(std::memcmp(&h,block+f.data-head,head)!=0)return false;
    }
    return true;
}
} // namespace ssd
