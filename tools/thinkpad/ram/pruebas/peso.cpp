#include "loader.hpp"
#include <iostream>
int main(int argc,char **argv)try{
    check(argc==2,"Usa 4B, 9B o 27B");
    llama_log_set([](ggml_log_level level,const char *s,void*){
        if(level<=GGML_LOG_LEVEL_WARN && level!=GGML_LOG_LEVEL_DEBUG)std::fputs(s,stderr);
    },nullptr);
    llama_backend_init();
    {
        Weights w;
        w.configure(argv[1]);w.start();
        Json info=w.resident.proof();
        info["id"]=w.cfg.id;info["ws"]=working_set();info["free"]=physical_free();
        info["ms"]=int(1000*(now()-w.loadStart));info["q4"]=q4mats;info["ffn"]=ffnMats;
        std::cout<<info.dump()<<std::endl;
    }
    llama_backend_free();return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
