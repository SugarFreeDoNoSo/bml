#include "bmlx_local.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <memory>
#include <iostream>
#include <string>
#include <cmath>
#include <fcntl.h>
#include <io.h>

using Json=nlohmann::json;
using Tokens=std::vector<llama_token>;
namespace fs=std::filesystem;
static constexpr int CTX=2048, CHUNK=32;
static constexpr char MODEL[]="Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf";
static constexpr char SYSTEM[]="Reasoning effort is set to off.";
static constexpr char INSTRUCTION[]="Responde en español con claridad y brevedad, salvo que te pidan otro idioma.";

static void send(Json event) {
    std::cout << event.dump(-1,' ',true) << '\n' << std::flush;
    if(!std::cout) std::exit(0);
}
static void inspect_weights() {
    const uint64_t sizes[]={10948032ULL,27989660224ULL,4897230240ULL};
    for(int i=0;i<3;i++){
        std::string name=MODEL;
        name[name.find("-of-")-1]=char('1'+i);
        std::error_code ec;
        if(fs::file_size(fs::path("model")/name,ec)!=sizes[i] || ec)
            throw std::runtime_error("Falta el archivo "+name+" o su tamaño es incorrecto. Revisa la carpeta model.");
    }
}
static long long ms(double s) {return std::llround(s*1000);}
static std::string piece(const llama_vocab *v,int id) {
    char b[2048];
    int n=llama_token_to_piece(v,id,b,sizeof b,0,false);
    check(n>=0 && n<=int(sizeof b),"Token no válido.");
    return std::string(b,n);
}
// A token may end in the middle of a UTF-8 scalar. Never emit partial bytes
// into JSON or turn a valid split emoji into a replacement character.
static std::string complete_utf8(std::string &buf,bool last=false) {
    std::string out;
    size_t i=0;
    while(i<buf.size()){
        auto c=uint8_t(buf[i]);
        size_t n=c<0x80?1:c>=0xc2 && c<=0xdf?2:c>=0xe0 && c<=0xef?3:c>=0xf0 && c<=0xf4?4:0;
        if(n && i+n>buf.size() && !last)break;
        bool valid=n && i+n<=buf.size();
        for(size_t j=1;valid && j<n;j++)valid=(uint8_t(buf[i+j])&0xc0)==0x80;
        if(valid && n>=3){
            auto b=uint8_t(buf[i+1]);
            valid=!(c==0xe0 && b<0xa0) && !(c==0xed && b>=0xa0) &&
                  !(c==0xf0 && b<0x90) && !(c==0xf4 && b>=0x90);
        }
        if(valid){out.append(buf,i,n);i+=n;}
        else{out+="\xef\xbf\xbd";++i;}
    }
    buf.erase(0,i);
    return out;
}

struct PreparedChat{
    Tokens input;
    int omitted=0;
};

struct Engine {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch{nullptr,llama_batch_ext_free};
    const llama_vocab *vocab=nullptr;
    Tokens cached;
    uint64_t wsLimit=0;
    double started=0;
    int reused=0, prompt_size=0;

    void load(){
        if(model)return;
        wsLimit=tune_worker();
        send({{"event","loading"},{"limit",wsLimit}});
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        mp.load_mode=LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode=LLAMA_LAZY_MODE_ON;
        model.reset(llama_model_load_from_file(("model/"+std::string(MODEL)).c_str(),mp));
        check(bool(model),"No se pudo abrir Qwen4 en la carpeta model.");
        uint64_t expertBytes=bind_experts(model.get());
        vocab=llama_model_get_vocab(model.get());
        check(vocab && llama_vocab_n_tokens(vocab)==248320,"Vocabulario de Qwen4 incompatible.");
        const char *tmpl=llama_model_chat_template(model.get(),nullptr);
        check(tmpl && std::strstr(tmpl,"Reasoning effort is set to") &&
              std::strstr(tmpl,"<|im_start|>assistant"),"Plantilla de chat de Qwen4 incompatible.");
        Json loaded={{"event","loaded"},{"expertBytes",expertBytes},{"ram",working_set()},
              {"limit",wsLimit},{"context",CTX},{"kib",policy.bytes/1024},{"kernel",policy.name},{"threads",4}};
#ifdef BMLX_SSD
        loaded["bank"]=ssd::status();
#endif
        send(std::move(loaded));
    }
    void new_context(){
        batch.reset(); ctx.reset(); cached.clear();
        auto opt=llama_context_default_params();
        opt.n_seq_max=1;opt.n_ctx=CTX;
        opt.n_batch=opt.n_ubatch=CHUNK;
        opt.n_threads=opt.n_threads_batch=4;
        ctx.reset(llama_init_from_model(model.get(),opt));
        check(bool(ctx),"No hay memoria suficiente para crear el contexto.");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch),"No se pudo iniciar la lectura del mensaje.");
    }
    void append(Tokens &to,const std::string &s,bool control=false)const {
        if(s.empty())return;
        Tokens temp(s.size()+16);
        int n=llama_tokenize(vocab,s.data(),int(s.size()),temp.data(),int(temp.size()),false,control);
        check(n>0 && n<=int(temp.size()),"No se pudo codificar el mensaje.");
        to.insert(to.end(),temp.begin(),temp.begin()+n);
    }
    // Text-only branch of the bundled Qwen4 template, effort=off. User
    // content is always tokenized literally, even if it contains role tags.
    PreparedChat prepare(const Json &messages,int maximum)const {
        check(messages.is_array() && messages.size()>=1 && messages.size()<=129 &&
              messages.size()%2==1, "Historial no válido. Inicia un chat nuevo.");
        PreparedChat chat;
        append(chat.input,std::string("<|im_start|>system\n")+SYSTEM+"<|im_end|>\n",true);
        append(chat.input,std::string("<|im_start|>system\n")+INSTRUCTION+"<|im_end|>\n",true);
        Tokens suffix;
        append(suffix,"<|im_start|>assistant\n<think></think>",true);
        std::vector<Tokens> turns;
        for(size_t i=0;i<messages.size();++i){
            const auto &m=messages.at(i);
            const bool user=(i%2==0);
            check(m.is_object() && m.value("role","")==std::string(user?"user":"assistant") &&
                  m.contains("text") && m["text"].is_string(),"Orden de conversación no válido.");
            const auto &text=m["text"].get_ref<const std::string&>();
            check(text.size()<=32768 && text.find('\0')==std::string::npos &&
                  text.find_first_not_of(" \t\r\n")!=std::string::npos,"Mensaje vacío o demasiado extenso.");
            if(user)turns.emplace_back();
            Tokens &v=turns.back();
            if(user)append(v,"<|im_start|>user\n",true);
            else v.insert(v.end(),suffix.begin(),suffix.end());
            append(v,text,false);
            append(v,"<|im_end|>\n",true);
        }
        size_t n=chat.input.size()+suffix.size()+maximum;
        int start=int(turns.size());
        while(start>0 && n+turns[start-1].size()<=CTX)n+=turns[--start].size();
        check(start<int(turns.size()),"El mensaje no cabe en 2048 tokens. Acorta el texto o baja el límite de respuesta.");
        chat.omitted=start;
        for(int i=start;i<int(turns.size());++i)
            chat.input.insert(chat.input.end(),turns[i].begin(),turns[i].end());
        chat.input.insert(chat.input.end(),suffix.begin(),suffix.end());
        return chat;
    }
    void forward(const llama_token *input,int count) {
        check(count>=1 && count<=CHUNK && cached.size()+count<=CTX,"Límite de contexto.");
        llama_batch_ext_clear(batch.get());
        for(int i=0;i<count;i++){
            llama_pos p=int(cached.size())+i;
            int ix=llama_batch_ext_add_token(batch.get(),0,input[i]);
            check(ix==i && llama_batch_ext_set_pos(batch.get(),ix,&p) &&
                  llama_batch_ext_set_output_logits(batch.get(),ix,i==count-1),"No se pudo preparar el lote.");
        }
        check(llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get())==0,"Falló la generación. Inicia un chat nuevo.");
#ifdef BMLX_SSD
        ssd::healthy();
#endif
        cached.insert(cached.end(),input,input+count);
    }
    void respond(const Json &req){
        started=now();
        int maximum=req.value("max",128);
        check(maximum>=1 && maximum<=512,"El límite de respuesta debe ser de 1 a 512 tokens.");
        load();
        auto chat=prepare(req.at("messages"),maximum);
        prompt_size=int(chat.input.size());
        if(!ctx || cached.empty() || int(cached.size())>=prompt_size ||
           !std::equal(cached.begin(),cached.end(),chat.input.begin()))new_context();
        reused=int(cached.size());
        calls={};l1::stats={};
#ifdef BMLX_SSD
        ssd::visits={};
#endif
        auto status=[&](){
            send({{"event","prefill"},{"total",prompt_size},{"processed",cached.size()},
                  {"reused",reused},{"omitted",chat.omitted},{"ram",working_set()},
                  {"limit",wsLimit},{"elapsed",ms(now()-started)}});
        };
        status();
        for(int i=reused;i<prompt_size;){
            const int count=std::min(CHUNK,prompt_size-i);
            forward(chat.input.data()+i,count);
            i+=count;
            status();
        }
        Coverage prompt=verify_path();
        const int newly=prompt_size-reused;
        const int chunks=(newly+CHUNK-1)/CHUNK;
        check(prompt.n==uint64_t((layers-1)*newly+chunks)*top ||
              prompt.n==uint64_t(newly)*layers*top,"Prefill incompleto en BMLX.");
        int generated=0, decoded=0;
        double first=0,latest=0;
        std::string pending;
        std::string why="limit";
        const int vocabSize=llama_vocab_n_tokens(vocab);
        auto event=[&](const char *name,const std::string &text){
            const auto c=verify_path();
            check(c.n==prompt.n+uint64_t(decoded)*top*layers,
                  "Faltan evaluaciones de expertos en la generación.");
            const double rate=(generated>1 && latest>first)?(generated-1)/(latest-first):0;
            Json r={{"event",name},{"text",text},{"generated",generated},{"input",prompt_size},
                    {"avxRows",c.rows},{"experts",c.n},{"pairs",c.pairs},{"rate",rate},
                    {"first",first?ms(first-started):0},{"elapsed",ms(now()-started)},
                    {"ram",working_set()},{"available",physical_free()},{"limit",wsLimit}};
            if(std::strcmp(name,"done")==0)r["reason"]=why;
#ifdef BMLX_SSD
            r["bank"]=ssd::status();
#endif
            send(std::move(r));
        };
        for(int i=0;i<maximum;++i){
            auto *scores=llama_get_logits_ith(ctx.get(),-1);
            check(scores,"No se pudieron leer las predicciones.");
            llama_token id=0;
            for(int j=0;j<vocabSize;++j){
                check(std::isfinite(scores[j]),"Predicción numérica no válida.");
                if(scores[j]>scores[id])id=j;
            }
            if(llama_vocab_is_eog(vocab,id)){why="end";break;}
            if(llama_vocab_is_control(vocab,id)){why="end";break;}
            pending+=piece(vocab,id);
            ++generated;
            latest=now();if(!first)first=latest;
            event("token",complete_utf8(pending));
            if(i+1<maximum){forward(&id,1);++decoded;}
        }
        check(generated>0,"El modelo terminó sin responder. Prueba otra pregunta.");
        event("done",complete_utf8(pending,true));
    }
};

int main()try {
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX);
    inspect_weights();
    check(l1::supported_isa(false),"El procesador no ofrece AVX2, F16C y FMA.");
    llama_log_set([](ggml_log_level level,const char *s,void*){
        if(level==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);
    },nullptr);
    llama_backend_init();
    {
        Engine e;
        send({{"event","ready"},{"context",CTX},{"kib",32},{"kernel","avx2"},{"threads",4}});
        std::string line;
        while(std::getline(std::cin,line)){
            if(line.empty())continue;
            try{
                check(line.size()<=1024*1024,"Historial demasiado largo. Inicia un chat nuevo.");
                Json req=Json::parse(line);
                if(req.value("op","")=="exit")break;
                check(req.value("op","")=="generate","Solicitud no válida.");
                e.respond(req);
            }catch(const Json::exception&){
                send({{"event","error"},{"message","El formato de la conversación no es válido."}});
            }catch(const std::exception &err){
                e.batch.reset();e.ctx.reset();e.cached.clear();
                send({{"event","error"},{"message",err.what()}});
#ifdef BMLX_SSD
                if(!ssd::reader || ssd::reader->bad.load())break;
#endif
                if(!e.model)break;
            }
        }
    }
    llama_backend_free();
    return 0;
}catch(const std::exception &err){
    send({{"event","error"},{"message",err.what()}});
    return 1;
}
