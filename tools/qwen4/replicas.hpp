#pragma once
#include "fused_perf.hpp"
#include <sys/wait.h>
#include <fcntl.h>
#include <cerrno>
#include <filesystem>

// CPU-only benchmark. Fork after all loader threads have left and before
// creating any context. The inherited bank stays read-only, while each
// process owns its graph, scheduler, slots, recurrent state and KV.
static void child_job(llama_model *model,Cluster &cluster,const std::string &job) {
    if (job.rfind("fuse-",0)==0) {
#ifdef BMLX_DAG
        auto line=job.substr(5);
        std::replace(line.begin(),line.end(),'-',' ');
        std::istringstream cfg(line);
        std::string cap,mode,extra;
        int lanes,steps;
        check((cfg>>cap>>mode>>lanes>>steps) && !(cfg>>extra) &&
              (lanes==2 || lanes==4 || lanes==8) && steps>0 && steps<=2048,"fusion job");
        if (cap=="0") {
            check(mode=="base","fusion reference");
            unsetenv("BMLX_SHARE_INPUT");
        } else {
            check(mode=="serial" || mode=="avx2","fusion mode");
            setenv("BMLX_FUSE",cap.c_str(),1);
            if (mode=="serial") setenv("BMLX_FUSE_SERIAL","1",1);
            setenv("BMLX_SHARE_INPUT","1",1);
        }
        check(fused::current().cap<=unsigned(lanes),"fusion width above lane count");
        auto cases="1 "+std::to_string(lanes)+" "+std::to_string(steps)+" 8 1 4 1";
        setenv("BMLX_CASES",cases.c_str(),1);
        setenv("BMLX_FUSION_PANEL","1",1);
        setenv("BMLX_FIXED","1",1);
        fused::CacheCounters counters;
        counters.start();
        run_suite(model,cluster);
        counters.finish();
#else
        check(false,"fusion benchmark requires DAG");
#endif
    } else if (job.rfind("l1-",0)==0) {
        auto line=job.substr(3);
        std::replace(line.begin(),line.end(),'-',' ');
        std::istringstream cfg(line);
        std::string kib,mode,pair,extra;
        int lanes,steps;
        check((cfg>>kib>>mode>>pair>>lanes>>steps) && !(cfg>>extra) &&
              (lanes==1 || lanes==2 || lanes==4) && steps>0 && steps<=2048,
              "tile job");
        if (kib=="0") {
            check((mode=="base" || mode=="reuse") && pair=="0","invalid reference");
            if (mode=="reuse") setenv("BMLX_SHARE_INPUT","1",1);
            else unsetenv("BMLX_SHARE_INPUT");
        } else {
            setenv("BMLX_L1_KIB",kib.c_str(),1);
            setenv("BMLX_L1_DOT",mode.c_str(),1);
            setenv("BMLX_L1_PAIR",pair.c_str(),1);
            setenv("BMLX_SHARE_INPUT","1",1);
        }
        const auto &p=l1::current();
        auto cases="1 "+std::to_string(lanes)+" "+std::to_string(steps)+" 8 1 4 1";
        setenv("BMLX_CASES",cases.c_str(),1);
        setenv("BMLX_FIXED","1",1);
        run_suite(model,cluster);
        if (p.bytes) l1::report(p);
    } else if (job=="closed") {
        run_suite(model,cluster);
    } else if (job=="fixed" || job=="natural") {
        if (job=="natural") unsetenv("BMLX_FIXED");
        else setenv("BMLX_FIXED","1",1);
        setenv("BMLX_HOLDOUT","1",1);
        setenv("BMLX_CASES","1 2 1024 8 1 4 1;1 2 2048 8 1 4 1",1);
        run_suite(model,cluster);
        for (int i=0;i<2;++i) for (int j=1;j<=2;++j) {
            auto name="text-"+std::to_string(i)+"-"+std::to_string(j)+".txt";
            std::filesystem::rename(name,job+"-"+name);
        }
    } else if (job=="profile") {
        setenv("BMLX_PROFILE","layer-ops",1);
        setenv("BMLX_CASES","1 2 8 8 1 2 1",1);
        run_suite(model,cluster);
    } else if (job.rfind("probe-",0)==0) {
        const auto mode=job.substr(6);
        const auto path=std::filesystem::current_path();
        if (mode=="slot") setenv("BMLX_ROTATE","1",1);
        else if (mode=="neighbor") setenv("BMLX_OTHER_PREFIX","1",1);
        else setenv("BMLX_OUTPUT",mode.c_str(),1);
        setenv("BMLX_REPLAY",(path/"input.h1").c_str(),1);
        setenv("BMLX_REPLAY_DUMP",(path/(job+".rp")).c_str(),1);
        setenv("BMLX_CASES","1 2 8 8 1 2 1",1);
        run_suite(model,cluster);
    } else serve(model,cluster,job.c_str());
}
static void replicas(llama_model *model,Cluster &cluster,const char *schedule) {
    namespace fs=std::filesystem;
    check(cluster.local && !getenv("BMLX_OUTPUT") && !getenv("BMLX_PROFILE") &&
          !getenv("BMLX_REPLAY") && !getenv("BMLX_SERVICE"),"isolated fork test only");
    check(std::distance(fs::directory_iterator("/proc/self/task"),fs::directory_iterator{})==1,
          "replica parent must be single threaded");
    std::ifstream src(schedule);
    std::string line;
    int group=0;
    while (std::getline(src,line)) {
        std::istringstream in(line);
        std::vector<std::string> jobs;
        std::string job;
        while (in>>job) jobs.push_back(job);
        check(group<96 && !jobs.empty() && (jobs.size()<=2 || (jobs[0]=="long" && jobs.size()==4)),"replica schedule");
        scaling::Cohort cohort;
        if (jobs[0]=="long") {
#ifdef BMLX_DAG
            check(!getenv("BMLX_HOLDOUT") && !getenv("BMLX_CASES") && nodes==4,"isolated long trial");
            cohort.configure(line.substr(4));
            jobs.resize(cohort.workers);
#else
            check(false,"long trials require DAG");
#endif
        }
        std::vector<pid_t> children;
        fflush(nullptr);
        const double start=now();
        for (size_t i=0;i<jobs.size();i++) {
            const std::string log="fork-"+std::to_string(group)+"-"+std::to_string(i)+".log";
            pid_t pid=fork();
            if (pid==0) {
                int fd=open(log.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);
                if (fd<0 || dup2(fd,STDOUT_FILENO)<0) _exit(126);
                close(fd);
                try {
                    if (cohort.workers) {
                        cohort.bind(int(i));
                        scaling::active=&cohort;
                        setenv("BMLX_FUSE","4",1);
                        setenv("BMLX_SHARE_INPUT","1",1);
                        setenv("BMLX_FIXED","1",1);
                        std::string cases=std::to_string(cohort.first())+" "+std::to_string(cohort.lanes)+
                            " "+std::to_string(scaling::Cohort::rounds)+" 8 1 "+std::to_string(cohort.threads)+" 1";
                        setenv("BMLX_CASES",cases.c_str(),1);
                        run_suite(model,cluster);
                    } else child_job(model,cluster,jobs[i]);
                    puts("COMPLETE");
                    _exit(fflush(stdout)==0?0:2);
                } catch(const std::exception &e) {
                    fprintf(stderr,"trial %d/%zu failed: %s\n",group,i,e.what());
                    _exit(2);
                }
            }
            if (pid<0) break;
            children.push_back(pid);
        }
        bool complete=children.size()==jobs.size();
        for (auto pid:children) {
            int status=0;
            pid_t waited;
            do {waited=waitpid(pid,&status,0);} while (waited<0 && errno==EINTR);
            if (waited!=pid || !WIFEXITED(status) || WEXITSTATUS(status)) complete=false;
        }
        printf("REPLICAS group=%d n=%zu seconds=%.9f ok=%d\n",group++,jobs.size(),now()-start,int(complete));
    }
    check(src.eof() && group,"missing jobs");
}
