#pragma once
#include "common.hpp"
namespace q4 {
constexpr U Width=2048, Hidden=512, Layers=40, GlobalLayer=40, Streams=4, Words=248320;
constexpr U Tile=32768, PerFile=8192, Tensors=882, MainTensors=762;
constexpr L PayloadBytes=32886833664ull, FileBytes=L(Tile)*PerFile;
constexpr U MaxFiles=96;
// This ABI is specific to one pinned quantization. Authenticate the entire
// inventory (including the tokenizer, per-file hashes and checksums) before
// interpreting any offsets, even if a missing seal has been recreated.
inline constexpr char indexSha[]="52de6b54f413e7c148be460612bb36990ec1ac99794343a4ca1ec50dfa1c1f12";
constexpr U Begin=248045, End=248046, Pad=248044;
enum Kind : U { Float=0,Q8=8,Q4K=12,IQ4=20,BF16=30 };
enum Scope : U { Global, Ple, Dense, Recurrent, Every };
struct Shape {
    const char *name;
    Scope scope;
    Kind kind;
    U cols,rows,planes;
    bool active(U l)const{
        if(l==GlobalLayer || scope==Global)return l==GlobalLayer && scope==Global;
        if(scope==Ple)return l==1;
        if(scope==Every)return true;
        return (l%4==3)==(scope==Dense);
    }
    U stride()const{
        switch(kind){
          case Float:return 4*cols;
          case BF16:return 2*cols;
          case Q8:return cols/32*34;
          case IQ4:return cols/32*18;
          case Q4K:return cols/256*144;
        }
        throw std::runtime_error("Tipo de matriz no compatible.");
    }
    L bytes()const{return L(stride())*rows*planes;}
};
#include "shapes.inc"
struct Tensor {
    U layer,slot,type,cols,rows,planes,stride,perTile,first,count;
};
// Fixed-size data slots store complete rows. The index is separate so even
// a full-width 8192 x float row fits without splitting it across two tiles.
struct Block { U tensor,row,count,crc; };
struct Object { L bytes=0;Hash hash{}; };
struct Program {
    char magic[8]={'B','M','L','X','Q','4','N','1'};
    U version=1,tile=Tile,files=0,blocks=0;
    L payload=PayloadBytes;
    U layers=Layers,streams=Streams,words=Words,width=Width,active=8,experts=256;
    U heads=16,kvHeads=2,dim=256,rope=64,idxHeads=4,idxDim=128,top=2048,pool=4;
    float theta=10000000.f,eps=1.e-6f;
    U qk=16,values=32,inner=128,conv=4;
    U gram=3,gramHeads=8,start=Begin,stop=End,pad=Pad,context=1048576;
    U reserved[2]{};
    L multipliers[3]={23703573157769ull,20109073645365ull,8052911324071ull};
    U offsets[16]={0,10000019,20000098,30000201,40000322,50000461,60000602,70000771,
                   80000960,90001183,100001412,110001659,120001912,130002173,140002444,150002747};
    U buckets[16]={10000019,10000079,10000103,10000121,10000139,10000141,10000169,10000189,
                   10000223,10000229,10000247,10000253,10000261,10000271,10000303,10000339};
    // Bit 0 selects attention, bit 1 inserts the n-gram layer before attention.
    U ops[Layers]{};
    U tensors=Tensors,core=MainTensors;
    Object vocab,weights[MaxFiles],bank[ssd::bundle_count];
    Tensor table[Tensors]{};
    ssd::Plan routing{};
    U footer=0;
};
static_assert(sizeof(Tensor)==40 && sizeof(Block)==16 && sizeof(Object)==40);
static_assert(sizeof(Program)==208576 && offsetof(Program,multipliers)==144);
inline string filename(U file){return "nucleo-"+std::to_string(file)+".bmlx";}
constexpr char indexName[]="indice.bmlx",vocabName[]="vocabulario.bmlx",sealName[]="sello.bmlx";
inline U expertKind(Slot slot){
    if(slot==FfnGateExps)return bmlx::Gate;
    if(slot==FfnUpExps)return bmlx::Up;
    if(slot==FfnDownExps)return bmlx::Down;
    throw std::runtime_error("Proyección de experto desconocida.");
}
inline Slot expertSlot(U kind){
    constexpr Slot list[]={FfnGateExps,FfnUpExps,FfnDownExps};
    return list[kind];
}
inline void arrange(Program &p){
    U n=0,core=0,pos=0;L bytes=0;
    for(U l=0;l<=GlobalLayer;++l){
        if(l<Layers)p.ops[l]=U(l%4==3)|(U(l==1)<<1);
        for(U s=0;s<Slots;++s){
            const Shape &v=shapes[s];
            if(!v.active(l))continue;
            const U stride=v.stride();
            check(n<Tensors && stride>0 && stride<=Tile,"Geometría de filas BMLX.");
            Tensor &t=p.table[n++];
            t={l,s,v.kind,v.cols,v.rows,v.planes,stride,Tile/stride,pos,0};
            bytes+=v.bytes();
            if(v.kind==Q4K){
                t.first=l*256;t.perTile=expertKind(Slot(s))==bmlx::Down?ssd::single:ssd::dual;
                t.count=(v.rows+t.perTile-1)/t.perTile*v.planes;
            }else{
                t.count=(v.rows+t.perTile-1)/t.perTile;
                pos+=t.count;
                ++core;
            }
        }
    }
    p.blocks=pos;
    p.files=(pos+PerFile-1)/PerFile;
    check(n==Tensors && core==MainTensors && bytes==PayloadBytes && p.files<=MaxFiles,
          "El esquema de Qwen 4 está incompleto.");
    ssd::geometry(p.routing);
}
inline void validate(const Program &p,const Block *data){
    auto ref=std::make_unique<Program>();
    arrange(*ref);
    check(!std::memcmp(&p,ref.get(),offsetof(Program,vocab)) &&
          !std::memcmp(p.table,ref->table,sizeof p.table),"Programa BMLX incompatible.");
    ssd::validate_plan(p.routing);
    check(p.vocab.bytes>0 && p.vocab.bytes<64*MiB,"Vocabulario incompatible.");
    for(U i=0;i<p.files;++i)
        check(p.weights[i].bytes==L(std::min(PerFile,p.blocks-i*PerFile))*Tile,"Longitud de fragmentos.");
    for(const auto &o:p.bank)check(o.bytes==ssd::bundle_bytes,"Banco incompleto.");
    for(U i=0;i<Tensors;++i){
        const auto &t=p.table[i];if(t.type==Q4K)continue;
        for(U j=0;j<t.count;++j){
            const auto &d=data[t.first+j];
            check(d.tensor==i && d.row==j*t.perTile && d.count==std::min(t.perTile,t.rows-d.row),
                  "Cobertura de bloques incorrecta.");
        }
    }
}
} // namespace q4
