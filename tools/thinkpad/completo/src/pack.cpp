// bmlx-pack is a single offline program. The inference executable has no
// source importer and cannot consult, repair or regenerate the package.
#include "source.hpp"
using namespace q4;

static void dense(const source::Model &model,Program &p,vector<Block> &index,const fs::path &out){
    vector<B> buffer(4*MiB,0);
    size_t pending=0;
    std::unique_ptr<Writer> file;
    U ordinal=0;
    for(U i=0;i<Tensors;++i){
        const auto &t=p.table[i];if(t.type==Q4K)continue;
        const B *src=model.src[t.layer][t.slot];
        for(U j=0;j<t.count;++j,++ordinal){
            check(t.first+j==ordinal,"Orden de fragmentos.");
            U shard=ordinal/PerFile;
            if(!file)file=std::make_unique<Writer>(out/filename(shard));
            U row=j*t.perTile,rows=std::min(t.perTile,t.rows-row),n=rows*t.stride;
            auto *dest=buffer.data()+pending;
            memcpy(dest,src+L(row)*t.stride,n);
            if(n<Tile)memset(dest+n,0,Tile-n);
            index[ordinal]={i,row,rows,crc(dest,Tile)};
            pending+=Tile;
            bool last=(ordinal+1)%PerFile==0 || ordinal+1==p.blocks;
            if(pending==buffer.size() || last){
                file->append(buffer.data(),pending);
                pending=0;
            }
            if(last){
                p.weights[shard]={file->length,file->finish()};file.reset();
                if(shard%8==0 || shard+1==p.files){
                    printf("CORE %u/%u tiles=%u\n",shard+1,p.files,ordinal+1);fflush(stdout);
                }
            }
        }
    }
    check(ordinal==p.blocks && !file,"Núcleo incompleto.");
}

static void routed(const source::Model &model,Program &p,const fs::path &out){
    vector<B> packed(ssd::expert_bytes);
    for(U group=0;group<ssd::per_part;++group){
        array<std::unique_ptr<Writer>,ssd::parts> streams;
        for(U node=0;node<ssd::parts;++node){
            U id=group*ssd::parts+node;
            streams[node]=std::make_unique<Writer>(out/ssd::name(id));
            streams[node]->put(ssd::outer(id));
        }
        for(U j=0;j<ssd::parts*ssd::per_bundle;++j){
            U key=group*ssd::parts*ssd::per_bundle+j;
            const U layer=key/256,expert=key%256;
            for(const auto &f:p.routing.schedule){
                const B *src=model.src[layer][expertSlot(f.kind)]+L(expert)*ssd::matrix_bytes;
                B *dst=packed.data()+f.data;
                auto h=f.header(key);
                memcpy(dst-ssd::head,&h,ssd::head);
                memcpy(dst,src+f.stride*f.row,h.size);
            }
            auto &a=p.routing.address[key];
            a=ssd::locate(key);a.crc=ssd::crc_expert(packed.data());
            auto &dst=*streams[bmlx::owner(key)];
            check(a.offset==dst.length && ssd::match_headers(p.routing,packed.data(),key),
                  "Índice de experto incorrecto.");
            dst.append(packed.data(),packed.size());
        }
        for(U node=0;node<ssd::parts;++node){
            auto &dst=*streams[node];U id=group*ssd::parts+node;
            check(dst.length==ssd::bundle_bytes,"Archivo de expertos incompleto.");
            p.bank[id]={dst.length,dst.finish()};
        }
        printf("EXPERTS %u/%u\n",(group+1)*ssd::parts*ssd::per_bundle,ssd::total);fflush(stdout);
    }
}

static void verify(const fs::path &dir,const string &name,const Object &o){
    Mapping m;
    m.open(dir/name,o.bytes);
    check(m.hash()==o.hash,"Error de lectura tras la compilación.");
}

int wmain(int argc,wchar_t **argv)try{
    SetConsoleOutputCP(CP_UTF8);
    check(argc==3,"Uso: bmlx-pack <origen> <destino nuevo>");
    cpu();const double started=now();
    check(SetProcessWorkingSetSizeEx(GetCurrentProcess(),4*MiB,3*GiB,
              QUOTA_LIMITS_HARDWS_MAX_ENABLE|QUOTA_LIMITS_HARDWS_MIN_DISABLE),
          "Límite de memoria del compilador.");
    const fs::path input=fs::absolute(argv[1]),out=fs::absolute(argv[2]);
    check(!fs::exists(out),"La carpeta ya existe. Elige otro destino sin sobrescribir el anterior.");
    auto p=std::make_unique<Program>();arrange(*p);
    L minimum=L(p->blocks)*Tile+L(ssd::bundle_count)*ssd::bundle_bytes+2*GiB;
    check(fs::space(out.parent_path()).available>=minimum,"Espacio en el SSD insuficiente.");
    auto stage=out;stage+=L".building-"+std::to_wstring(GetCurrentProcessId());
    const source::Model model(input);
    check(fs::create_directory(stage),"Se requiere una carpeta temporal nueva.");
    try{
        vector<Block> index(p->blocks);
        p->vocab=model.vocabulary(stage/vocabName);
        { Mapping m;m.open(stage/vocabName);Lexicon vocab;vocab.load(m); }
        printf("BPE tokens=%u merges=%u\n",Words,Pairs);fflush(stdout);
        dense(model,*p,index,stage);
        routed(model,*p,stage);
        validate(*p,index.data());
        Writer table(stage/indexName);table.put(*p);table.put_array(index);
        const Object identity{table.length,table.finish()};
        check(hex(identity.hash)==indexSha,"La compilación no reproduce el índice de la revisión fijada.");
        Writer seal(stage/sealName);seal.put(identity);seal.finish();
        printf("READBACK sha256=%s\n",hex(identity.hash).c_str());fflush(stdout);
        verify(stage,indexName,identity);verify(stage,vocabName,p->vocab);
        verify(stage,sealName,{sizeof identity,digest(&identity,sizeof identity)});
        for(U i=0;i<p->files;++i)verify(stage,filename(i),p->weights[i]);
        for(U i=0;i<ssd::bundle_count;++i)verify(stage,ssd::name(i),p->bank[i]);
        fs::rename(stage,out);
        printf("BMLX_OK tensors=%u core=%u expert=%u bytes=%llu tiles=%u files=%u seconds=%.3f\n",
            Tensors,MainTensors,Tensors-MainTensors,(unsigned long long)p->payload,
            p->blocks+ssd::tiles*ssd::total,p->files+ssd::bundle_count+3,now()-started);
    }catch(...){
        // Delete only named files in the private directory created by this invocation.
        std::error_code ec;
        if(fs::weakly_canonical(stage,ec)==stage && stage.parent_path()==out.parent_path()){
            for(U i=0;i<p->files;++i)fs::remove(stage/filename(i),ec);
            for(U i=0;i<ssd::bundle_count;++i)fs::remove(stage/ssd::name(i),ec);
            for(auto file:{indexName,sealName,vocabName})fs::remove(stage/file,ec);
            fs::remove(stage,ec);
        }
        throw;
    }
    return 0;
}catch(const std::exception &err){fprintf(stderr,"BMLX: %s\n",err.what());return 1;}
