#pragma once
#include "check.hpp"
#include <atomic>
#include <chrono>
#include <new>
#include <sched.h>
#include <sstream>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace bmlx::scaling {
// The parent is single-threaded until all workers have forked. Each child
// restricts its own allowed CPUs before GGML starts its pool.
class Cohort {
    using Counter=std::atomic<int>;
    static_assert(Counter::is_always_lock_free);
    Counter *ready=nullptr;
    int worker=-1;
    std::vector<int> cpus;
public:
    int workers=0, lanes=0, threads=0;
    constexpr static int rounds=32000;
    Cohort()=default;
    Cohort(const Cohort &)=delete;
    ~Cohort() {if (ready) munmap(ready,sizeof(Counter));}
    void configure(const std::string &job) {
        int budget,requests;
        std::istringstream in(job);
        std::string extra;
        check((in>>budget>>workers>>requests) && !(in>>extra) &&
              (budget==4 || budget==8 || budget==16) &&
              ((workers==budget/4 && (requests==workers || requests==workers*2 || requests==budget)) ||
               ((workers==budget/2 || workers==budget) && requests==budget)),"long cohort shape");
        lanes=requests/workers;
        threads=budget/workers;
        cpu_set_t mask;
        check(sched_getaffinity(0,sizeof(mask),&mask)==0,"read CPU set");
        for (int i=0;i<CPU_SETSIZE;++i) if (CPU_ISSET(i,&mask)) cpus.push_back(i);
        check(int(cpus.size())>=budget,"CPU budget exceeds affinity");
        auto *p=mmap(nullptr,sizeof(Counter),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
        check(p!=MAP_FAILED,"cohort barrier");
        ready=new(p) Counter{0};
    }
    int first() const {return 1+worker*lanes;}
    void bind(int rank) {
        check(ready && rank>=0 && rank<workers,"worker rank");
        worker=rank;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        printf("PIN rank=%d cpus=",rank);
        for (int k=0;k<threads;++k) {
            int i=cpus.at(rank*threads+k);
            CPU_SET(i,&mask);
            printf("%d,",i);
        }
        puts("");
        check(!sched_setaffinity(0,sizeof(mask),&mask),"pin worker");
    }
    void align() {
        using namespace std::chrono;
        const auto end=steady_clock::now()+minutes(5);
        ++*ready;
        while (ready->load()!=workers) {
            check(steady_clock::now()<end,"decode barrier timeout");
            std::this_thread::sleep_for(milliseconds(1));
        }
    }
};
inline Cohort *active=nullptr;
} // namespace bmlx::scaling
