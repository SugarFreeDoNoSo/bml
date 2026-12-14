#include "resident.hpp"
#include "trials.hpp"
#include "replicas.hpp"
// The scheduler passes connected sockets. This process owns the entire data plane.
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    bool probe=argc==3 && std::string(argv[2])=="--check";
    bool local=argc==3 && std::string(argv[2])=="--resident";
    check(probe || local || argc==nodes+2,"usage: bmlx-graph core.bmlx fd... | --resident | --check");
    const bool tiles=getenv("BMLX_L1_KIB") || getenv("BMLX_L1_DOT") || getenv("BMLX_L1_PAIR");
    if (tiles) check(local && !getenv("BMLX_FORK_TEST") && l1::current().bytes,"local L1 required");
    if (getenv("BMLX_FUSE") || getenv("BMLX_FUSE_SERIAL"))
        check(local && !tiles && getenv("BMLX_PROGRAM") && !getenv("BMLX_FORK_TEST") && !getenv("BMLX_SERVICE") &&
              !getenv("BMLX_REPLAY_SERIES") && fused::current().cap,"fusion requires resident suite");
    llama_backend_init();
    Cluster cluster;
#ifdef BMLX_DAG
    Drain drain{cluster};
#endif
    remote=&cluster;
    cluster.configure();
    check(!cluster.manifest.empty(),"expert manifest required");
    bool first=true;
#ifdef BMLX_DAG
    bmlx_dag::configure(cluster.manifest);
    first=bmlx_dag::program.stage!=2;
#endif
    if (local) {
        check(first,"resident mode requires one graph process");
#ifdef BMLX_DAG
        check(bmlx_dag::program.stage==3,"resident split graph");
#endif
        cluster.local=true;
    } else if (!probe) {
        for (int i=0;i<nodes;i++) cluster.fd[i]=tune(std::stoi(argv[i+2]));
    }
    auto t=now();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_ON;
    auto *model=llama_model_load_from_file(argv[1],mp);
    check(model,"load BMLX image");
    printf("MODEL seconds=%.3f\n",now()-t);
    Run run(model);
    if (!probe) {
#ifdef BMLX_DAG
        bmlx_dag::ready();
#endif
        if (local) load_resident(cluster,STDIN_FILENO);
        else if (first) cluster.load_s3();
#ifdef BMLX_DAG
        bmlx_dag::ready();
#endif
        if (auto *jobs=getenv("BMLX_FORK_TEST")) replicas(model,cluster,jobs);
        else if (auto *schedule=getenv("BMLX_REPLAY_SERIES")) probes(model,cluster,schedule);
        else if (auto *path=getenv("BMLX_SERVICE")) serve(model,cluster,path);
        else run_suite(model,cluster);
#ifdef BMLX_DAG
        if (bmlx_overlap()) {
            check(pending.joined && !pending.outstanding.valid() && !pending.failed,"missing joins");
            printf("OVERLAP joined=%u remote_s=%.9f available_s=%.9f wait_s=%.9f\n",
                   pending.joined,pending.elapsed,pending.concurrent,pending.wait);
        }
        bmlx_dag::report();
#endif
        if (tiles) l1::report(l1::current());
        if (first && !local) cluster.stop();
    }
    llama_model_free(model);
    llama_backend_free();
    puts("COMPLETE");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"bmlx-graph: %s\n",e.what());
    return 2;
}
