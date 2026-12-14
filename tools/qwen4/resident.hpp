#pragma once
#include "cluster.hpp"

namespace bmlx {
// The trusted launcher verifies the deployment hashes and streams each object
// exactly once. A missing final seal (including a late hash failure) is fatal.
inline void load_resident(Cluster &c,int fd) {
    auto start=now();
    uint64_t header[4];
    read_all(fd,header,sizeof header);
    const auto partitions=header[0], bundles=header[1], expected=header[2], budget=header[3];
    check((partitions==4 || partitions==16) && bundles>=partitions && bundles<=1024*partitions &&
          expected>0 && expected<=budget && budget<=128ull<<30,"bank limits");
    c.bank.resize(layers*experts);
    uint64_t bytes=0, allocated=0, records=0;
    for (uint64_t i=0;i<bundles;i++) {
        const auto outer=receive(fd);
        bytes+=sizeof(Header)+outer.size;
        check(bytes<=expected,"bank size");
        read_bundle(fd,outer,outer.key,[&](Header h) {
            auto &m=c.bank[h.key][h.kind];
            if (!m.rows) {
                check(supported(h.type),"bank type");
                allocated+=nrows(h.kind)*ggml_row_size(ggml_type(h.type),ncols(h.kind));
                check(allocated<=budget,"bank allocation budget");
            }
            m.append(h,fd);
            ++records;
        },partitions);
    }
    char seal[64];
    read_all(fd,seal,sizeof seal);
    char extra;
    check(bytes==expected && allocated+(records+bundles)*sizeof(Header)==bytes &&
          c.manifest.size()==64 && !memcmp(c.manifest.data(),seal,64) && ::read(fd,&extra,1)==0,
          "unsealed bank");
    for (const auto &e:c.bank) for (unsigned k=Gate;k<=Down;++k)
        check(e[k].rows==nrows(k),"incomplete bank");
    printf("BANK manifest=%s partitions=%llu bundles=%llu records=%llu rpc=0\n",
        c.manifest.c_str(),(unsigned long long)partitions,(unsigned long long)bundles,
        (unsigned long long)records);
    printf("TRANSFER mode=shared cap=0 frames=0 payload=%llu\n",(unsigned long long)allocated);
    printf("RESIDENT nodes=1 bytes=%llu seconds=%.6f\n",(unsigned long long)allocated,now()-start);
}
}
