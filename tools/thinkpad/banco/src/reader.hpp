#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#include "layout.hpp"
#include <nlohmann/json.hpp>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <memory>

namespace ssd {
namespace fs=std::filesystem;
using Doc=nlohmann::json;
inline constexpr char directory[]="Qwen4-35B-A3B-BMLX-L1-32";
inline constexpr const char *ids[]={
    "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
    "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
    "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"
};

inline std::string read_small(const fs::path &path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    check(bool(f),"Falta el banco BMLX o su índice. Comprueba la carpeta model.");
    const auto n=f.tellg();
    check(n>0 && n<=1024*1024,"Longitud de índice BMLX no válida.");
    std::string raw(size_t(n),'\0');
    f.seekg(0);
    check(bool(f.read(raw.data(),n)),"No se pudo leer el índice BMLX.");
    return raw;
}
inline std::string sha256(const std::string &raw){
    BCRYPT_ALG_HANDLE provider=nullptr;
    check(BCryptOpenAlgorithmProvider(&provider,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"SHA256");
    Byte hash[32];
    const auto result=BCryptHash(provider,nullptr,0,(Byte*)raw.data(),ULONG(raw.size()),hash,sizeof(hash));
    BCryptCloseAlgorithmProvider(provider,0);
    check(result>=0,"SHA256");
    std::string out;
    for(auto b:hash){
        constexpr char hex[]="0123456789abcdef";
        out+=hex[b>>4]; out+=hex[b&15];
    }
    return out;
}

// A live handle denies writes and deletion for as long as a view can be used.
struct Mapping {
    HANDLE file=INVALID_HANDLE_VALUE;
    HANDLE map=nullptr;
    const Byte *data=nullptr;
    Mapping()=default;
    Mapping(const Mapping&)=delete;
    Mapping& operator=(const Mapping&)=delete;
    ~Mapping(){
        if(data)UnmapViewOfFile(data);
        if(map)CloseHandle(map);
        if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);
    }
    void open(const fs::path &path,const Doc &stamp,uint64_t size,bool view){
        check(stamp.at("name")==path.filename().string() && stamp.at("bytes")==size,
              "El sello BMLX no corresponde al archivo.");
        file=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,
                         OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        check(file!=INVALID_HANDLE_VALUE,"No se pudo abrir un archivo de pesos en modo de lectura.");
        LARGE_INTEGER bytes{}; FILETIME ft{};
        check(GetFileSizeEx(file,&bytes) && uint64_t(bytes.QuadPart)==size &&
              GetFileTime(file,nullptr,nullptr,&ft),"Tamaño de pesos incorrecto.");
        const uint64_t ticks=uint64_t(ft.dwHighDateTime)<<32 | ft.dwLowDateTime;
        check(stamp.at("mtime_ns")==((ticks-116444736000000000ULL)*100),
              "Han cambiado los pesos desde el sellado. Verifica el banco BMLX.");
        if(view){
            map=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
            check(map,"No se pudo mapear un fragmento BMLX.");
            data=static_cast<const Byte*>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));
            check(data,"No se pudo leer un fragmento BMLX.");
        }
    }
};

struct Reader {
    Plan plan{};
    Mapping source[3], bundle[bundle_count];
    std::array<std::atomic<bool>,total> checked{};
    std::atomic<unsigned> seen{0};
    std::atomic<bool> bad{false};
    std::string identity;
    double open_ms=0;
    explicit Reader(const fs::path &model="model"){
        const double start=now();
        validate_abi();
        for(auto &v:checked)v.store(false,std::memory_order_relaxed);
        const auto dir=model/directory;
        const auto raw=read_small(dir/"bank.json");
        auto seal=read_small(dir/"bank.sha256");
        while(!seal.empty()&&(seal.back()=='\n'||seal.back()=='\r'))seal.pop_back();
        check(sha256(raw)==seal,"Sello del banco BMLX no válido.");
        const Doc lock=Doc::parse(raw);
        const auto manifest=read_small(dir/"manifest.json");
        identity=sha256(manifest);
        check(lock.at("schema")=="thinkpad-qwen4-l1-v1" && lock.at("manifest")==identity &&
              lock.at("sources").size()==3 && lock.at("bundles").size()==bundle_count,
              "El manifiesto no coincide con el banco.");
        const Doc doc=Doc::parse(manifest);
        check(doc.at("schema")=="bmlx-qwen4-experts-v1" && doc.at("workers")==parts &&
              doc.at("shards").size()==parts && doc.at("model").size()==3,"Banco BMLX incompatible.");
        const auto index=read_small(dir/"plan.l1");
        check(sizeof plan==index.size() && sha256(index)==lock.at("plan"),"Índice L1 dañado.");
        std::memcpy(&plan,index.data(),sizeof plan);
        validate_plan(plan);
        const uint64_t sizes[]={10948032ULL,27989660224ULL,4897230240ULL};
        for(unsigned i=0;i<3;++i){
            std::string input="Qwen4-35B-A3B-Q4_K_M-0000"+std::to_string(i+1)+"-of-00003.gguf";
            const auto &item=lock.at("sources").at(i);
            check(doc.at("model").at(i)==ids[i] && item.at("sha256")==ids[i],"Otro modelo de origen.");
            source[i].open(model/input,item,sizes[i],false);
        }
        for(unsigned i=0;i<bundle_count;++i){
            const auto &group=doc.at("shards").at(i%parts);
            const auto &item=group.at(i/parts);
            check(group.size()==per_part && item.at("file")==name(i) && item.at("bytes")==bundle_bytes &&
                  item.at("sha256").get_ref<const std::string&>().size()==64,"Parte BMLX incompatible.");
            bundle[i].open(dir/name(i),lock.at("bundles").at(i),bundle_bytes,true);
            const Header h=outer(i);
            check(!std::memcmp(&h,bundle[i].data,head),"Cabecera del banco BMLX dañada.");
        }
        open_ms=1000*(now()-start);
    }
    const Byte *get(unsigned key){
        const auto &a=plan.address[key];
        const auto *block=bundle[a.file].data+a.offset;
        if(!checked[key].load(std::memory_order_acquire)){
            if(crc_expert(block)!=a.crc || !match_headers(plan,block,key)){
                bad.store(true,std::memory_order_release);
                return nullptr;
            }
            if(!checked[key].exchange(true,std::memory_order_acq_rel))
                seen.fetch_add(1,std::memory_order_relaxed);
        }
        return block;
    }
};
} // namespace ssd
