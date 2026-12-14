#pragma once
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace bmlx::fused {
// Count the process's own userspace loads including newly created workers.
// The trial includes context creation, prefill, decode and teardown.
// Never relax host permissions. An unavailable event has no numeric count.
class CacheCounters {
    struct Counter { const char *name; int fd; int error; };
    std::vector<Counter> events;

    void add(const char *label,unsigned type,uint64_t config) {
        perf_event_attr attr{};
        attr.size=sizeof(attr);
        attr.type=type;
        attr.config=config;
        attr.inherit=1;
        attr.exclude_kernel=1;
        attr.exclude_hv=1;
        attr.read_format=PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
        int fd=int(syscall(SYS_perf_event_open,&attr,0,-1,-1,PERF_FLAG_FD_CLOEXEC));
        events.push_back({label,fd,fd<0?errno:0});
    }
public:
    CacheCounters()=default;
    CacheCounters(const CacheCounters &)=delete;
    CacheCounters &operator=(const CacheCounters &)=delete;
    ~CacheCounters() {for (auto e:events) if (e.fd>=0) close(e.fd);}

    void start() {
        std::ifstream cpu("/proc/cpuinfo");
        std::string line;
        bool clx=false;
        while (std::getline(cpu,line)) if (line.rfind("model name",0)==0) {
            clx=line.find("Intel(R) Xeon(R) Platinum 8259CL")!=std::string::npos;
            break;
        }
        if (clx) {
            // Intel Cascade Lake X MEM_LOAD_RETIRED.L{1,2,3}_MISS.
            add("retired_l1",PERF_TYPE_RAW,0x08d1);
            add("retired_l2",PERF_TYPE_RAW,0x10d1);
            add("retired_l3",PERF_TYPE_RAW,0x20d1);
        } else {
            constexpr unsigned miss=(PERF_COUNT_HW_CACHE_OP_READ<<8) |
                                    (PERF_COUNT_HW_CACHE_RESULT_MISS<<16);
            add("read_l1d",PERF_TYPE_HW_CACHE,PERF_COUNT_HW_CACHE_L1D|miss);
            events.push_back({"read_l2",-1,ENOTSUP});
            add("read_llc",PERF_TYPE_HW_CACHE,PERF_COUNT_HW_CACHE_LL|miss);
        }
    }
    void finish() {
        for (auto e:events) if (e.fd>=0) ioctl(e.fd,PERF_EVENT_IOC_DISABLE,0);
        for (auto e:events) {
            struct {uint64_t raw,enabled,running;} counts{};
            const auto n=e.fd>=0?read(e.fd,&counts,sizeof counts):-1;
            if (n!=sizeof counts || !counts.running || counts.running>counts.enabled) {
                printf("PMU event=%s available=0 error=%d\n",e.name,
                       e.fd<0?e.error:(n<0?errno:ENODATA));
            } else {
                printf("PMU event=%s available=1 raw=%llu enabled=%llu running=%llu\n",e.name,
                       (unsigned long long)counts.raw,(unsigned long long)counts.enabled,
                       (unsigned long long)counts.running);
            }
        }
    }
};
} // namespace bmlx::fused
