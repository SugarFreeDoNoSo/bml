#include "cli.hpp"
#ifndef BMLX_CONSOLE_ONLY
#include "window.hpp"
#endif
using namespace q4;

int wmain(int argc,wchar_t **argv){
    bool gui=false;
    try{
        const Options options(argc,argv);
#ifndef BMLX_CONSOLE_ONLY
        if(options.mode==Mode::Window){
            gui=true;
            FreeConsole();
            return window(options);
        }
#else
        check(options.mode!=Mode::Window,"Usa --chat o --pregunta.");
#endif
        Console terminal;
        return runCli(options);
    }catch(const std::exception &e){
        if(gui){
            MessageBoxW(nullptr,wide(e.what()).c_str(),L"BMLX · Qwen 4",MB_ICONERROR);
        }else{
            Console terminal;
            std::cerr<<"BMLX: "<<e.what()<<"\n";
        }
        return 1;
    }
}
