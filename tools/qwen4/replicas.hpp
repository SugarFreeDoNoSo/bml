#pragma once
#include <sys/wait.h>
#include <fcntl.h>
#include <cerrno>
#include <filesystem>

// CPU-only benchmark. Fork after all loader threads have left and before
// creating any context. The inherited bank stays read-only, while each
// process owns its graph, scheduler, slots, recurrent state and KV.
static void child_job(llama_model *model,Cluster &cluster,const std::string &job) {
    if (job=="closed") {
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
        check(group<32 && !jobs.empty() && jobs.size()<=2,"replica schedule");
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
                    child_job(model,cluster,jobs[i]);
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
