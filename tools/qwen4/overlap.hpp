#pragma once
#include "check.hpp"
#include <chrono>
#include <future>
#include <vector>
#include <algorithm>

namespace bmlx {
// One owner and at most one outstanding dispatch. Failure poisons the stream.
struct Pending {
    using Result=std::vector<float>;
    using Clock=std::chrono::steady_clock;
    std::future<Result> outstanding;
    Clock::time_point start,end;
    int layer=-1;
    bool failed=false;
    unsigned joined=0;
    double elapsed=0, concurrent=0, wait=0;

    template<class Job> void launch(int id,Job job) {
        check(!failed && !outstanding.valid() && id>=0 && id<40,"invalid async launch");
        layer=id;
        outstanding=std::async(std::launch::async,[this,job=std::move(job)]() mutable {
            start=Clock::now();
            auto data=job();
            end=Clock::now();
            return data;
        });
    }
    Result join(int id) {
        check(outstanding.valid() && id==layer,"late or duplicate join");
        const auto barrier=Clock::now();
        failed=true;
        auto data=outstanding.get();
        const auto done=Clock::now();
        using Seconds=std::chrono::duration<double>;
        wait+=Seconds(done-barrier).count();
        elapsed+=Seconds(end-start).count();
        concurrent+=std::max(0.,Seconds(std::min(end,barrier)-start).count());
        layer=-1;
        ++joined;
        failed=false;
        return data;
    }
    void cancel() {
        failed=true;
        if (outstanding.valid()) {
            outstanding.wait();
            outstanding={};
        }
    }
};
}
