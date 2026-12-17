#pragma once
#include "session.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>

namespace q4 {
enum class Mode {Window,Ask,Chat,Info,Verify,Tokenize,Help};
struct Options {
    Mode mode=Mode::Window;
    fs::path folder=home()/L"modelo";
    U maximum=192,context=MaxContext;
    string question;
    bool json=false,scores=false;
    static U number(std::wstring_view s,U max){
        U n=0;
        check(!s.empty(),"Falta un número.");
        for(wchar_t c:s){
            check(c>=L'0' && c<=L'9',"Se requiere un entero positivo.");
            n=10*n+U(c-L'0');
            check(n<=max,"Número superior al límite.");
        }
        check(n>0,"Se requiere un entero positivo.");
        return n;
    }
    Options(int argc,wchar_t **argv){
        bool selected=false;
        auto choose=[&](Mode m){
            check(!selected,"Usa un solo modo de ejecución.");
            selected=true;mode=m;
        };
        for(int i=1;i<argc;++i){
            const std::wstring_view flag=argv[i];
            auto value=[&](){check(++i<argc,"Falta un argumento.");return argv[i];};
            if(flag==L"--ayuda"||flag==L"--help"||flag==L"-h")choose(Mode::Help);
            else if(flag==L"--ventana")choose(Mode::Window);
            else if(flag==L"--chat")choose(Mode::Chat);
            else if(flag==L"--verificar")choose(Mode::Verify);
            else if(flag==L"--info")choose(Mode::Info);
            else if(flag==L"--pregunta"||flag==L"--tokenizar"){
                choose(flag==L"--pregunta"?Mode::Ask:Mode::Tokenize);question=narrow(value());
                check(!question.empty(),"Falta el texto.");
            }else if(flag==L"--max")maximum=number(value(),MaxReply);
            else if(flag==L"--contexto")context=number(value(),MaxContext);
            else if(flag==L"--modelo")folder=fs::absolute(value());
            else if(flag==L"--json")json=true;
            else if(flag==L"--huella")scores=true;
            else throw std::runtime_error("Opción desconocida. Consulta bmlx --ayuda.");
        }
        check(context>maximum,"El contexto debe superar al límite de respuesta.");
        check(mode!=Mode::Window || !(json||scores),"Usa --pregunta o --chat para métricas.");
    }
};

inline string quote(std::string_view input){
    string result="\"";
    for(B c:input){
        if(c=='"'||c=='\\'){result+='\\';result+=char(c);}
        else if(c=='\n')result+="\\n";
        else if(c=='\r')result+="\\r";
        else if(c=='\t')result+="\\t";
        else if(c<32){
            char hex[8];std::snprintf(hex,sizeof hex,"\\u%04x",unsigned(c));result+=hex;
        }else result+=char(c);
    }
    return result+'"';
}
inline string idsJson(const Tokens &ids){
    string result="[";
    for(U id:ids){if(result.size()>1)result+=',';result+=std::to_string(id);}
    return result+']';
}
inline void printJson(const Result &r,L limit){
    const auto &s=r.stats;
    std::cout<<std::fixed<<std::setprecision(6)
        <<"{\"event\":\"done\",\"text\":"<<quote(r.answer)
        <<",\"input\":"<<r.input<<",\"reused\":"<<r.reused<<",\"omitted\":"<<r.omitted
        <<",\"generated\":"<<r.generated<<",\"reason\":"<<quote(r.reason())
        <<",\"first\":"<<r.first*1000<<",\"elapsed\":"<<r.elapsed*1000
        <<",\"rate\":"<<r.rate()<<",\"ram\":"<<r.ram<<",\"limit\":"<<limit
        <<",\"experts\":"<<s.experts<<",\"pairs\":"<<s.pairs<<",\"seen\":"<<r.uniqueExperts
        <<",\"coreChecked\":"<<r.uniqueTiles<<",\"coreTiles\":"<<s.denseTiles
        <<",\"expertTiles\":"<<s.expertTiles<<",\"avxRows\":"<<s.expertRows
        <<",\"sparseQueries\":"<<s.sparseQueries<<",\"evalTokens\":"<<s.evalTokens
        <<",\"logits\":"<<s.logits<<",\"inputIds\":"<<idsJson(r.prompt)
        <<",\"ids\":"<<idsJson(r.ids);
    if(r.terminal!=Words)std::cout<<",\"terminal\":"<<r.terminal;
    if(!r.scoreHash.empty())std::cout<<",\"sha256\":"<<quote(r.scoreHash);
    std::cout<<"}\n"<<std::flush;
}

inline std::atomic<bool> interrupt{false};
inline BOOL WINAPI control(DWORD event){
    if(event!=CTRL_C_EVENT && event!=CTRL_BREAK_EVENT)return FALSE;
    interrupt=true;return TRUE;
}
struct Console {
    UINT input=GetConsoleCP(),output=GetConsoleOutputCP();
    Console(){
        if(input)SetConsoleCP(CP_UTF8);
        if(output)SetConsoleOutputCP(CP_UTF8);
        SetConsoleCtrlHandler(control,TRUE);
    }
    ~Console(){
        SetConsoleCtrlHandler(control,FALSE);
        if(input)SetConsoleCP(input);
        if(output)SetConsoleOutputCP(output);
    }
};
inline bool readQuestion(string &text){
    DWORD mode=0;HANDLE in=GetStdHandle(STD_INPUT_HANDLE);
    if(!GetConsoleMode(in,&mode))return bool(std::getline(std::cin,text));
    std::wstring line;
    while(line.size()<65536){
        wchar_t buf[1024];DWORD n=0;
        if(!ReadConsoleW(in,buf,1024,&n,nullptr)||!n)return false;
        line.append(buf,n);
        if(line.back()==L'\n')break;
    }
    while(!line.empty() && (line.back()==L'\n'||line.back()==L'\r'))line.pop_back();
    text=narrow(line);
    return true;
}
inline int runCli(const Options &args){
    if(args.mode==Mode::Help){
        std::cout<<
            "BMLX  ·  Qwen 4 35B-A3B Q4_K_M  ·  CPU AVX2\n"
            "  bmlx                           Abrir la ventana de chat\n"
            "  bmlx --pregunta \"texto\"        Generar una respuesta\n"
            "  bmlx --chat                    Conversar en la consola\n"
            "  bmlx --info                    Abrir y validar el índice\n"
            "  bmlx --verificar               Leer todo el modelo y validar SHA-256 y CRC\n"
            "  bmlx --tokenizar \"texto\"       Devolver los identificadores BPE del texto\n"
            "  --modelo CARPETA               Usar otro directorio de fragmentos\n"
            "  --max N                        Límite de respuesta de 1 a 1024 tokens\n"
            "  --contexto N                   Hasta 4096 tokens, incluida la respuesta\n"
            "  --json                         Escribir una línea JSON por respuesta\n"
            "  --huella                       Calcular SHA-256 de los logits de cada turno\n";
        return 0;
    }
    Session session(args.folder);
    if(args.mode==Mode::Tokenize){
        std::cout<<idsJson(Tokenizer{session.open().vocab}.encode(args.question))<<"\n";
        return 0;
    }
    if(args.mode==Mode::Info||args.mode==Mode::Verify){
        const double start=now();const bool verify=args.mode==Mode::Verify;
        auto &m=session.open();
        if(verify){
            if(!args.json)std::cerr<<"Verificando todos los fragmentos del SSD…\n";
            m.verifyAll(&interrupt);
        }
        const U count=m.plan.blocks+ssd::total*ssd::tiles;
        if(args.json){
            std::cout<<std::fixed<<std::setprecision(3)
               <<"{\"model\":\"Qwen4-35B-A3B-Q4_K_M\",\"sha256\":"<<quote(hex(m.identity))
               <<",\"files\":"<<m.fileCount()<<",\"bytes\":"<<m.fileBytes
               <<",\"payload\":"<<PayloadBytes<<",\"tensors\":"<<Tensors
               <<",\"experts\":"<<ssd::total<<",\"tileBytes\":"<<Tile
               <<",\"tiles\":"<<count<<",\"coreTiles\":"<<m.plan.blocks
               <<",\"allVerified\":"<<(verify?"true":"false")<<",\"layers\":"<<Layers
               <<",\"elapsed\":"<<(now()-start)*1000<<",\"limit\":"<<session.limit
               <<",\"ram\":"<<working()<<"}\n";
        }else std::cout<<"Qwen 4 35B-A3B Q4_K_M  ·  BMLX  ·  AVX2  ·  4 hilos\n"
               <<Tensors<<" tensores  ·  "<<Layers<<" capas  ·  "<<ssd::total<<" expertos\n"
               <<m.fileCount()<<" archivos BMLX  ·  "<<m.fileBytes<<" bytes  ·  "<<count
               <<" bloques de hasta 32 KiB\nSHA-256 del índice  "<<hex(m.identity)<<"\n"
               <<(verify?"Verificación completa correcta.":"Índice y vocabulario correctos. Se validarán los pesos al leerlos.")<<"\n";
        return 0;
    }
    const bool chat=args.mode==Mode::Chat;
    vector<string> messages;
    if(chat && !args.json)std::cout<<"BMLX  ·  Qwen 4 local\n/nuevo   /liberar   /salir\n";
    do{
        interrupt=false;
        string question=args.question;
        if(chat){
            if(!args.json)std::cout<<"\nTú  > "<<std::flush;
            if(!readQuestion(question))return 0;
            if(question=="/salir")return 0;
            if(question=="/nuevo"){messages.clear();session.clear();continue;}
            if(question=="/liberar"){session.release();continue;}
            if(question.find_first_not_of(" \t\r\n")==string::npos)continue;
            if(!args.json)std::cout<<"Qwen 4  > "<<std::flush;
        }
        messages.push_back(question);
        try{
            auto r=session.run(messages,args.maximum,args.context,interrupt,
                [&](const Progress &,std::string_view s){
                    if(!args.json && !s.empty())std::cout<<s<<std::flush;
                },args.scores);
            if(args.json)printJson(r,session.limit);
            else{
                std::cout<<"\n"<<std::flush;
                std::cerr<<std::fixed<<std::setprecision(2)<<r.generated<<" tokens  ·  "<<r.rate()
                         <<" tokens/s  ·  "<<r.first<<" s al primer token  ·  "<<r.reused<<" reutilizados\n";
                if(r.omitted)std::cerr<<"Turnos fuera del contexto: "<<r.omitted<<"\n";
                if(!r.scoreHash.empty())std::cerr<<"SHA-256  "<<r.scoreHash<<"\n";
            }
            if(r.omitted)messages.erase(messages.begin(),messages.begin()+2*r.omitted);
            messages.push_back(std::move(r.answer));
        }catch(const std::exception &e){
            messages.pop_back();
            if(!chat)throw;
            if(args.json)std::cout<<"{\"event\":\"error\",\"message\":"<<quote(e.what())<<"}\n"<<std::flush;
            else std::cerr<<"\n"<<e.what()<<"\n";
        }
    }while(chat);
    return 0;
}
} // namespace q4
