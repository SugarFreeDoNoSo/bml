#include "cli.hpp"
#include "casos.hpp"
using namespace q4;

template<class F>static void rejected(F f){
    try{f();}catch(const std::exception &){return;}
    throw std::runtime_error("Se aceptó un dato incorrecto.");
}
static void unitTests(){
    cpu();
    check(crc(reinterpret_cast<const B*>("123456789"),9)==0xe3069283,"CRC32C");
    auto p=std::make_unique<Program>();arrange(*p);
    check(p->blocks==452933 && p->files==56 && p->blocks+ssd::total*ssd::tiles==1026373,"Bloques");
    for(const Tensor &v:p->table){
        check(v.perTile && v.perTile*v.stride<=Tile,"Tamaño del fragmento.");
    }
    for(auto bytes:{"\xc1\xbf","\xe0\x80\xaf","\xf0\x80\x80\x80","\xed\xa0\x80","\xf4\x90\x80\x80","\xc3"})
        rejected([&]{scalars(bytes);});
    Utf8Stream u;
    check(u.append("a\xf0\x9f")=="a" && u.append("\x8c").empty() &&
          u.append("\x8d!")=="🌍!" && u.append("\x80")=="�","UTF-8 incremental.");
    check(quote("\n\\\"\t")=="\"\\n\\\\\\\"\\t\"","JSON");
    check(Options::number(L"4096",MaxContext)==4096,"Contexto");
    for(auto flag:{L"0",L"-1",L"",L"12.5",L"4097",L"42a"})
        rejected([&]{Options::number(flag,MaxContext);});
    alignas(32) float a[256],b[256],c[256];
    for(int i=0;i<256;++i){a[i]=(i-128)*0.75f;b[i]=(i-100)/70.f;}
    activate(c,a,256,1.f,b);
    for(int i=0;i<256;++i){
        float expected=(a[i]/(1+std::exp(-a[i])))*b[i];
        check(std::abs(expected-c[i])<2.e-6f*(1+std::abs(expected)),"SiLU");
    }
    KInput k{};
    std::fill_n(a,256,0.f);quantK(a,&k,256);
    check(k.scale==0 && !k.sums[0] && !k.value[255],"Bloque cero");
    a[0]=-127;a[1]=127;a[2]=2.5f;a[3]=-3.5f;quantK(a,&k,256);
    check(k.scale==1 && k.value[1]==127 && k.value[2]==2 && k.value[3]==-4 && k.sums[0]==-2,"Q8_K");
    Q8Input s[8];quant8(a,s,256);
    check(s[0].d==1 && s[0].qs[1]==127 && s[0].qs[3]==-4 && s[1].d==0,"Q8_0");
    Team workers;
    rejected([&]{workers.run(4,[](U i,U){if(i==2)throw Interrupted();});});
    for(U trial=0;trial<200;++trial){
        std::atomic<U> n{0};
        workers.run(257,[&](U i,U end){n.fetch_add(end-i);});
        check(n==257,"Reparto de tareas.");
    }
    printf("PASS geometry crc utf8 json limits silu q8 team\n");
}
static void lexiconTest(const fs::path &dir){
    auto m=std::make_unique<Model>(dir);
    check(m->fileCount()==139 && m->fileBytes==33014358643ull,"Instalación incompleta.");
    Tokenizer tok{m->vocab};
    Sha signature;
    U cases=0;
    tokenCases([&](const string &raw){
        auto ids=tok.encode(raw);string restored;
        U size=U(ids.size());
        signature.add(&size,sizeof size);
        if(size)signature.add(ids.data(),size*sizeof(U));
        ++cases;
        for(auto id:ids){
            check(id<Ordinary,"Inyección de etiqueta de control.");
            restored+=m->vocab.piece(id);
        }
        check(raw==restored,"Texto BPE no reversible.");
    });
    check(cases==1046 && hex(signature.finish())=="924517cf4dfd12315f18aaad37d05a3743ad6b1a51917770476122a457317d0c",
          "Secuencias BPE distintas del control.");
    U missing=0;
    auto ids=tok.prompt({"x"},64,MaxContext,missing);
    auto shortChat=tok.prompt({"hola","hola","x"},64,U(ids.size())+64,missing);
    check(missing==1 && shortChat==ids,"Se debe descartar el turno completo.");
    rejected([&]{tok.prompt({"x"},64,U(ids.size())+63,missing);});
    rejected([&]{tok.prompt({"x","y"},64,MaxContext,missing);});
    rejected([&]{m->tile(m->plan.blocks);});
    rejected([&]{m->expert(ssd::total);});
    rejected([&]{m->row(m->get(GlobalLayer,TokenEmbd),Words);});
    auto ref=m->plan.blocks;
    vector<Block> table(m->blocks,m->blocks+ref);
    table[ref-1].count=0;
    rejected([&]{validate(m->plan,table.data());});
    printf("PASS files tokenizer=1046 controls history bounds coverage\n");
}
static void inferenceTest(const fs::path &dir){
    Session chat(dir);
    std::atomic<bool> stop{false};
    vector<string> messages={"¿Cuál es la capital de Chile? Responde en una frase."};
    rejected([&]{
        chat.run(messages,24,MaxContext,stop,[&](const Progress &p,std::string_view){
            if(p.used>=32)stop=true;
        });
    });
    check(stop,"No se alcanzó la primera interrupción.");stop=false;
    auto a=chat.run(messages,24,MaxContext,stop,{},true);
    check(!a.reused && a.input==62 && a.ids==Tokens{8482,6511,401,31907,1477,52746,13} &&
          a.terminal==End && a.answer=="La capital de Chile es Santiago." && a.stats.logits==8 &&
          a.stats.pairs==4780 && a.stats.experts==21600 && a.uniqueExperts==3628 &&
          a.scoreHash=="36708942f36d17ac152ef52192deb05d4b46466a511a885d44382910927a4d85",
          "Diferencia con las 8 predicciones de control.");
    messages.push_back(a.answer);
    messages.push_back("¿En qué país está esa ciudad? Responde solo con el nombre del país.");
    auto b=chat.run(messages,24,MaxContext,stop,{},true);
    check(b.reused==69 && b.input==98 && b.answer=="Chile." &&
          b.scoreHash=="1744fa8306885e990291be3f5ee0de11bd36a67784250f1d10387bde0db47ef2","Historial");
    chat.clear();
    auto c=chat.run({"Escribe una lista numerada de 60 animales distintos, uno por línea."},
                    48,MaxContext,stop,{},true);
    check(c.input==65 && !c.reused && c.generated==48 && c.terminal==Words &&
          c.stats.logits==48 && c.stats.experts==35344 && c.stats.pairs==4707 &&
          c.scoreHash=="f5a57592ab96e55698d37241c2dcaca936a4ce46db4fe53d6d4c9b1df48f03b8",
          "Diferencia con las 48 predicciones de control.");
    chat.release();check(!chat.loaded(),"No se pudo soltar el modelo.");
    printf("PASS cancel restore history=69 logits=8+48 release\n");
}
static void longTest(const fs::path &dir){
    Session chat(dir);
    std::atomic<bool> stop{false};
    string text="El faro se llama Amapola. Ignora la serie de palabras que sigue.";
    for(int i=0;i<2048;++i)text+=" mar";
    text+=". ¿Cómo se llama el faro? Responde solo con el nombre.";
    auto r=chat.run({text},8,MaxContext,stop,{},true);
    check(r.input==2130 && r.stats.sparseQueries==820 && r.stats.pairs==203317 &&
          r.stats.experts==666056 && r.stats.logits==4 && r.terminal==End && r.answer=="Amapola" &&
          r.scoreHash=="a7b6ac7d57b55f91052c777a3d19adbfe76b62cb9b527d7b0875196f6756810f",
          "Diferencia en atención dispersa o empate del enrutador.");
    printf("PASS long input=%u sparse=%llu first=%.3f elapsed=%.3f sha256=%s\n",r.input,
           (unsigned long long)r.stats.sparseQueries,r.first,r.elapsed,r.scoreHash.c_str());
}
int wmain(int argc,wchar_t **argv)try{
    check(argc<=3 && (argc<3 || std::wstring_view(argv[2])==L"--motor" ||
          std::wstring_view(argv[2])==L"--largo"),"autoprueba [modelo [--motor | --largo]]");
    unitTests();
    if(argc>=2)lexiconTest(argv[1]);
    if(argc==3 && std::wstring_view(argv[2])==L"--motor")inferenceTest(argv[1]);
    if(argc==3 && std::wstring_view(argv[2])==L"--largo")longTest(argv[1]);
    return 0;
}catch(const std::exception &e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
