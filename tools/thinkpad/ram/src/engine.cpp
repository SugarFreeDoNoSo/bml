#include "loader.hpp"
#include <iostream>
#include <string>
#include <cmath>
#include <fcntl.h>
#include <io.h>

using Tokens=std::vector<llama_token>;
static constexpr int CTX=2048, CHUNK=32;
static constexpr char INSTRUCTION[]="Responde en español con claridad y brevedad, salvo que te pidan otro idioma.";

static void send(Json event) {
    std::cout << event.dump(-1,' ',true) << '\n' << std::flush;
    if(!std::cout) std::exit(0);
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

struct Engine : Weights {
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx{nullptr,llama_free};
    std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)> batch{nullptr,llama_batch_ext_free};
    Tokens cached;
    double started=0;
    int reused=0, prompt_size=0;

    void load(const std::string &id){
        if(model){check(id==cfg.id,"Para cambiar de modelo libera la RAM primero.");return;}
        configure(id);
        send({{"event","loading"},{"model",id},{"limit",wsLimit},{"fileBytes",cfg.fileBytes}});
        start();
        Json info=resident.proof();
        uint64_t repacked=0;
        for(const auto &[name,t]:model->tensors_by_name)
            if(t->buffer && std::strcmp(ggml_backend_buffer_name(t->buffer),"CPU_REPACK")==0)++repacked;
        info.update({{"event","loaded"},{"model",id},{"ram",working_set()},{"loadMs",ms(now()-loadStart)},
            {"limit",wsLimit},{"context",CTX},{"kib",policy.bytes/1024},{"kernel",mode},
            {"threads",4},{"repacked",repacked},{"q4matrices",q4mats},{"matrices",ffnMats},{"available",physical_free()}});
        send(info);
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
    // Text-only, thinking disabled. Preserve the empty assistant reasoning
    // wrapper on prior turns for deterministic prefix reuse. User text is literal.
    PreparedChat prepare(const Json &messages,int maximum)const {
        check(messages.is_array() && messages.size()>=1 && messages.size()<=129 &&
              messages.size()%2==1, "Historial no válido. Inicia un chat nuevo.");
        PreparedChat chat;
        append(chat.input,std::string("<|im_start|>system\n")+INSTRUCTION+"<|im_end|>\n",true);
        Tokens suffix;
        append(suffix,"<|im_start|>assistant\n<think>\n\n</think>\n\n",true);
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
        cached.insert(cached.end(),input,input+count);
    }
    void respond(const Json &req){
        started=now();
        int maximum=req.value("max",128);
        check(maximum>=1 && maximum<=512,"El límite de respuesta debe ser de 1 a 512 tokens.");
#if !defined(BENCH_RAM) && !defined(LLAMA_PURO)
        // Use the same worker binary for both sides of the matched comparison.
        const bool standard=req.value("engine","bmlx")=="llama";
        if(!model)mode=standard?"stock":"avx2";
        check(standard==(mode=="stock"),"Se debe descargar el modelo antes de cambiar de motor.");
#endif
        load(req.value("model","4B"));
#ifdef BENCH_RAM
        if(req.contains("profile")){
            mode=req.at("profile").get<std::string>();
            init_dense(model.get(),cfg);
            batch.reset();ctx.reset();cached.clear();
        }
        std::vector<int> proof_ids;
#ifdef COMPARATIVA
        const auto replay=req.value("replay",std::vector<int>{});
        check(replay.empty() || int(replay.size())==maximum,"Secuencia de comparación incompleta.");
        std::vector<int> chosen;
        std::vector<int64_t> stepUs;
        double previous=0;
#endif
#endif
        if(physical_free()<900*MiB)throw std::runtime_error("Hay poca memoria disponible. Prueba el modelo de 4B.");
        auto io0=io_status();
        resident.audit();
        const double preStart=now();
        auto chat=prepare(req.at("messages"),maximum);
        prompt_size=int(chat.input.size());
        if(!ctx || cached.empty() || int(cached.size())>=prompt_size ||
           !std::equal(cached.begin(),cached.end(),chat.input.begin()))new_context();
        reused=int(cached.size());
        reset_counts();
        auto status=[&](){
            send({{"event","prefill"},{"total",prompt_size},{"processed",cached.size()},
                  {"reused",reused},{"omitted",chat.omitted},{"ram",working_set()},
                  {"limit",wsLimit},{"elapsed",ms(now()-started)}});
        };
        status();
        for(int i=reused;i<prompt_size;){
            const int count=std::min(CHUNK,prompt_size-i);
            check(physical_free()>=768*MiB,"Memoria disponible demasiado baja. Prueba el modelo de 4B.");
            forward(chat.input.data()+i,count);
            i+=count;
            status();
        }
        const int newly=prompt_size-reused;
        const int chunks=(newly+CHUNK-1)/CHUNK;
        const auto prompt=verify_path(newly,chunks);
        auto preTime=ms(now()-preStart);
        resident.audit();
        auto startMem=memory_status();
        uint64_t lowFree=physical_free();
        int generated=0, decoded=0;
        double first=0,latest=0;
        std::string pending;
        std::string why="limit";
        const int vocabSize=llama_vocab_n_tokens(vocab);
        auto event=[&](const char *name,const std::string &text){
            const auto c=verify_path(newly+decoded,chunks+decoded);
            lowFree=std::min(lowFree,physical_free());
            check(lowFree>=768*MiB,"Memoria disponible demasiado baja. Prueba el modelo de 4B.");
            const double rate=(generated>1 && latest>first)?(generated-1)/(latest-first):0;
            Json r={{"event",name},{"text",text},{"generated",generated},{"input",prompt_size},
                    {"avxRows",c.simd},{"ggmlRows",c.ggml},{"rows",c.rows},{"projections",c.projections},{"pairs",c.pairs},{"rate",rate},
                    {"first",first?ms(first-started):0},{"elapsed",ms(now()-started)},
                    {"ram",working_set()},{"available",physical_free()},{"limit",wsLimit}};
            if(std::strcmp(name,"done")==0){
                const auto lastMem=memory_status();
                auto totalTime=ms(now()-started);
                resident.audit();
                const auto io1=io_status();
                r.update(resident.proof());
                r.update({{"reason",why},{"model",cfg.id},{"kernel",mode},{"kib",policy.bytes/1024},
                    {"minFree",lowFree},{"peakWS",lastMem.PeakWorkingSetSize},{"decodeFaults",lastMem.PageFaultCount-startMem.PageFaultCount},
                    {"readBytes",io1.ReadTransferCount-io0.ReadTransferCount},{"readOps",io1.ReadOperationCount-io0.ReadOperationCount},
                    {"totalMs",totalTime},{"prefillMs",preTime},{"prefillRows",prompt.rows},{"prefillAvx",prompt.simd},
                    {"reused",reused},{"newInput",newly},{"decodeSteps",decoded},{"decodeMs",ms(latest-first)}});
#ifdef BENCH_RAM
                r["ids"]=proof_ids;
#ifdef COMPARATIVA
                r["predicted"]=chosen;r["teacherForced"]=!replay.empty();
                r["inputIds"]=chat.input;r["stepUs"]=stepUs;
                std::map<std::string,int> buffers;
                for(const auto &[name,w]:model->tensors_by_name)if(w->buffer)buffers[ggml_backend_buffer_name(w->buffer)]++;
                r["buffers"]=buffers;
#ifdef LLAMA_PURO
                r["build"]="llama.cpp-native";
#elif defined(NATIVO)
                r["build"]="native-raw";
#else
                r["build"]="demo";
#endif
#endif
#endif
            }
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
#ifdef COMPARATIVA
            chosen.push_back(id);
            if(!replay.empty()){
                id=replay.at(i);
                check(id>=0 && id<vocabSize,"Token fuera del vocabulario.");
            }
#endif
            if(llama_vocab_is_eog(vocab,id)){why="end";break;}
            if(llama_vocab_is_control(vocab,id)){why="end";break;}
#ifdef BENCH_RAM
            proof_ids.push_back(id);
#endif
            pending+=piece(vocab,id);
            ++generated;
            latest=now();if(!first)first=latest;
#ifdef COMPARATIVA
            if(previous)stepUs.push_back(std::llround(1e6*(latest-previous)));
            previous=latest;
#endif
            event("token",complete_utf8(pending));
            if(i+1<maximum){forward(&id,1);++decoded;}
        }
        check(generated>0,"El modelo terminó sin responder. Prueba otra pregunta.");
        event("done",complete_utf8(pending,true));
    }
};

int main()try {
#ifdef LLAMA_PURO
    mode="stock";
#endif
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX);
    check(dense::l1::supported_isa(false),"El procesador no ofrece AVX2, F16C y FMA.");
    llama_log_set([](ggml_log_level level,const char *s,void*){
        if(level==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);
    },nullptr);
    llama_backend_init();
    {
        Engine e;
        send({{"event","ready"},{"context",CTX},{"threads",4},{"models",Json::array({"4B","9B","27B"})}});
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
                if(!e.resident.pinned)break;
            }
        }
    }
    llama_backend_free();
    return 0;
}catch(const std::exception &err){
    send({{"event","error"},{"message",err.what()}});
    return 1;
}
