#pragma once
#include "common.hpp"
#include <thread>
#include <condition_variable>
#include <mutex>
namespace q4 {
// Reuse three workers and the submitting thread. Each job owns its output
// range. No nested jobs. Workers may sleep while waiting for disk or input.
class Team {
    static constexpr U Threads=4;
    std::thread pool[Threads-1];
    std::mutex mutex;
    std::condition_variable ready;
    alignas(64) std::atomic<U> generation{0};
    alignas(64) std::atomic<U> finished{0};
    alignas(64) std::exception_ptr errors[Threads];
    bool exiting=false;
    void *arg=nullptr;
    void (*call)(void*,U,U)=nullptr;
    U work=0;
    void execute(U id)noexcept{
        try{call(arg,work*id/Threads,work*(id+1)/Threads);}
        catch(...){errors[id]=std::current_exception();}
    }
    void worker(U id){
        U seen=0;
        for(;;){
            for(int i=0;i<4096 && seen==generation.load(std::memory_order_acquire);++i)_mm_pause();
            if(seen==generation.load(std::memory_order_acquire)){
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock,[&]{return generation.load(std::memory_order_acquire)!=seen;});
            }
            seen=generation.load(std::memory_order_acquire);
            if(exiting)return;
            execute(id);
            finished.fetch_add(1,std::memory_order_release);
        }
    }
    void stop(){
        {
            std::lock_guard<std::mutex> lock(mutex);
            exiting=true;generation.fetch_add(1,std::memory_order_release);
        }
        ready.notify_all();
        for(auto &t:pool)if(t.joinable())t.join();
    }
public:
    Team(){
        try{for(U i=1;i<Threads;++i)pool[i-1]=std::thread(&Team::worker,this,i);}
        catch(...){stop();throw;}
    }
    Team(const Team&)=delete;
    ~Team(){stop();}
    template<class F>void run(U count,F f){
        if(count<=1){f(0,count);return;}
        finished.store(0,std::memory_order_relaxed);
        arg=&f;work=count;
        call=[](void *p,U a,U b){if(a<b)(*static_cast<F*>(p))(a,b);};
        {
            std::lock_guard<std::mutex> lock(mutex);
            generation.fetch_add(1,std::memory_order_release);
        }
        ready.notify_all();
        execute(0);
        U n=0;
        while(finished.load(std::memory_order_acquire)<Threads-1){
            if(++n%8192==0)SwitchToThread();
            else _mm_pause();
        }
        for(auto &e:errors)if(e){
            auto problem=e;
            for(auto &v:errors)v=nullptr;
            std::rethrow_exception(problem);
        }
    }
};
} // namespace q4
