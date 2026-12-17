#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define BMLX_STANDALONE
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include "../../banco/src/layout.hpp"

namespace q4 {
namespace fs=std::filesystem;
using bmlx::check;
using B=unsigned char;
using U=uint32_t;
using L=uint64_t;
using Hash=std::array<B,32>;
using std::string;
using std::vector;
using std::array;
constexpr L MiB=1ull<<20, GiB=1ull<<30;
inline double now(){
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
inline void cpu(){
    check(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
          __builtin_cpu_supports("f16c"),"BMLX necesita AVX2, FMA y F16C.");
    ssd::validate_abi();
}
inline std::wstring wide(std::string_view s){
    if(s.empty())return {};
    const int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0);
    check(n>0,"Texto UTF-8 incorrecto.");
    std::wstring w(n,0);
    MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),w.data(),n);
    return w;
}
inline string narrow(std::wstring_view w){
    if(w.empty())return {};
    const int n=WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,w.data(),int(w.size()),nullptr,0,nullptr,nullptr);
    check(n>0,"Texto UTF-16 incorrecto.");
    string s(n,0);
    WideCharToMultiByte(CP_UTF8,WC_ERR_INVALID_CHARS,w.data(),int(w.size()),s.data(),n,nullptr,nullptr);
    return s;
}
inline fs::path home(){
    std::wstring w(32768,0);
    auto n=GetModuleFileNameW(nullptr,w.data(),DWORD(w.size()));
    check(n && n<w.size(),"Ruta demasiado larga.");
    w.resize(n);
    return fs::path(w).parent_path();
}
inline string hex(const Hash &h){
    string s;
    constexpr char chars[]="0123456789abcdef";
    for(B b:h){s+=chars[b>>4];s+=chars[b&15];}
    return s;
}
struct Sha {
    BCRYPT_ALG_HANDLE alg=nullptr;
    BCRYPT_HASH_HANDLE h=nullptr;
    Sha(){
        check(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"SHA-256");
        if(BCryptCreateHash(alg,&h,nullptr,0,nullptr,0,0)<0){
            BCryptCloseAlgorithmProvider(alg,0);
            throw std::runtime_error("SHA-256 inicial");
        }
    }
    Sha(const Sha&)=delete;
    ~Sha(){BCryptDestroyHash(h);BCryptCloseAlgorithmProvider(alg,0);}
    void add(const void *p,L n){
        for(auto b=static_cast<const B*>(p);n;){
            ULONG step=ULONG(std::min<L>(n,4*MiB));
            check(BCryptHashData(h,const_cast<B*>(b),step,0)>=0,"SHA-256 lectura");
            n-=step;b+=step;
        }
    }
    Hash finish(){
        Hash hash{};
        check(BCryptFinishHash(h,hash.data(),hash.size(),0)>=0,"SHA-256 fin");
        return hash;
    }
};
inline Hash digest(const void *p,L n){Sha s;s.add(p,n);return s.finish();}
inline U crc(const B *p,size_t n){
    L acc=0xffffffff;
    for(;n>=8;n-=8,p+=8){L w;memcpy(&w,p,8);acc=_mm_crc32_u64(acc,w);}
    while(n--)acc=_mm_crc32_u8(U(acc),*p++);
    return U(acc)^0xffffffff;
}
struct Mapping {
    HANDLE file=INVALID_HANDLE_VALUE,map=nullptr;
    const B *data=nullptr;
    L size=0;
    Mapping()=default;
    Mapping(const Mapping&)=delete;
    ~Mapping(){close();}
    void close(){
        if(data){UnmapViewOfFile(data);data=nullptr;}
        if(map){CloseHandle(map);map=nullptr;}
        if(file!=INVALID_HANDLE_VALUE){CloseHandle(file);file=INVALID_HANDLE_VALUE;}
    }
    void open(const fs::path &path,L expected=0,L maximum=64*GiB){
        check(!data,"Mapa ya abierto.");
        file=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL,nullptr);
        LARGE_INTEGER sz{};
        if(file==INVALID_HANDLE_VALUE || !GetFileSizeEx(file,&sz) || sz.QuadPart<=0 ||
           L(sz.QuadPart)>maximum || (expected && expected!=L(sz.QuadPart)))
            throw std::runtime_error("Archivo ausente o de tamaño incorrecto: "+narrow(path.filename().wstring()));
        size=sz.QuadPart;
        map=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
        check(map,"No se pudo crear el mapa de lectura.");
        data=static_cast<const B*>(MapViewOfFile(map,FILE_MAP_READ,0,0,0));
        check(data,"No se pudo abrir el mapa de lectura.");
    }
    Hash hash() const {
        if(size<=32*MiB)return digest(data,size);
        // Stream large file checks with bounded buffers, without faulting the
        // entire read-only view into the working set before inference.
        LARGE_INTEGER begin{};
        check(SetFilePointerEx(file,begin,nullptr,FILE_BEGIN),"Inicio de lectura de pesos.");
        vector<B> buffer(4*MiB);
        Sha s;
        for(L at=0;at<size;){
            DWORD got=0,n=DWORD(std::min<L>(buffer.size(),size-at));
            check(ReadFile(file,buffer.data(),n,&got,nullptr)&&got==n,"Lectura de pesos.");
            s.add(buffer.data(),got);at+=got;
        }
        return s.finish();
    }
};
struct Writer {
    HANDLE file;
    Sha sha;
    L length=0;
    explicit Writer(const fs::path &p){
        file=CreateFileW(p.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
        check(file!=INVALID_HANDLE_VALUE,"No se pudo crear un archivo nuevo.");
    }
    Writer(const Writer&)=delete;
    ~Writer(){if(file!=INVALID_HANDLE_VALUE)CloseHandle(file);}
    void append(const void *p,size_t n){
        check(n<=UINT32_MAX,"Bloque de salida excesivo.");
        if(!n)return;
        DWORD done=0;
        check(WriteFile(file,p,DWORD(n),&done,nullptr)&&done==n,"Error al escribir en el SSD.");
        sha.add(p,n);length+=n;
    }
    template<class T>void put(const T &v){
        static_assert(std::is_trivially_copyable_v<T>);
        append(&v,sizeof v);
    }
    template<class T>void put_array(const vector<T> &v){
        static_assert(std::is_trivially_copyable_v<T>);
        append(v.data(),v.size()*sizeof(T));
    }
    Hash finish(){
        check(FlushFileBuffers(file),"Error al sincronizar el SSD.");
        check(CloseHandle(file),"Error al cerrar el archivo.");
        file=INVALID_HANDLE_VALUE;
        return sha.finish();
    }
};
struct Cursor {
    const B *ptr;
    size_t left;
    const B *take(size_t n){
        check(n<=left,"Datos truncados.");
        auto p=ptr;ptr+=n;left-=n;return p;
    }
    template<class T>T get(){
        static_assert(std::is_trivially_copyable_v<T>);
        T t;memcpy(&t,take(sizeof t),sizeof t);return t;
    }
    template<class T>void copy(T &out){memcpy(&out,take(sizeof(T)),sizeof(T));}
};
inline L working(){
    PROCESS_MEMORY_COUNTERS pm{};
    check(GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof pm),"Consulta de memoria.");
    return pm.WorkingSetSize;
}
inline L tune(){
    cpu();
    MEMORYSTATUSEX mem{};mem.dwLength=sizeof mem;
    check(GlobalMemoryStatusEx(&mem),"No se pudo consultar la memoria.");
    check(mem.ullAvailPhys>=3*GiB,"Se necesitan al menos 3 GiB de memoria disponible.");
    const L limit=std::min<L>(7680*MiB,mem.ullAvailPhys-1536*MiB);
    check(SetProcessWorkingSetSizeEx(GetCurrentProcess(),4*MiB,limit,
          QUOTA_LIMITS_HARDWS_MAX_ENABLE|QUOTA_LIMITS_HARDWS_MIN_DISABLE),"Límite de RAM.");
    check(SetProcessAffinityMask(GetCurrentProcess(),15),"Se requieren cuatro núcleos.");
    return limit;
}
} // namespace q4
