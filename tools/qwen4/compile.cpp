// Offline Qwen4 expert compiler. No network or llama runtime.
#include "cluster.hpp"
#include <sys/stat.h>

int main(int argc,char **argv) try {
    using namespace bmlx;
    check(argc>=3,"usage: bmlx-compile new-output-dir ordered-gguf-shards...");
    check(mkdir(argv[1],0700)==0,"create new output directory");
    Cluster compiler;
    compiler.bundled=true;
    compiler.output=argv[1];
    compiler.distribute(argc-2,argv+2);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"bmlx-compile: %s\n",e.what());
    return 2;
}
