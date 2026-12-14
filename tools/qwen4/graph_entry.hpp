#ifdef BMLX_DAG
#include "dag_runtime.hpp"
#endif
// The scheduler passes connected sockets. This process owns the entire data plane.
int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    bool probe=argc==3 && std::string(argv[2])=="--check";
    check(probe || argc==nodes+2,"usage: bmlx-graph core.bmlx fd... | --check");
    llama_backend_init();
    Cluster cluster;
    remote=&cluster;
    cluster.configure();
    check(!cluster.manifest.empty(),"expert manifest required");
    bool first=true;
#ifdef BMLX_DAG
    bmlx_dag::configure(cluster.manifest);
    first=bmlx_dag::program.stage!=2;
#endif
    if (!probe) {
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
        if (first) cluster.load_s3();
#ifdef BMLX_DAG
        bmlx_dag::ready();
#endif
        run_suite(model,cluster);
#ifdef BMLX_DAG
        bmlx_dag::report();
#endif
        if (first) cluster.stop();
    }
    llama_model_free(model);
    llama_backend_free();
    puts("COMPLETE");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"bmlx-graph: %s\n",e.what());
    return 2;
}
