// Exercise the actual suite loop, greedy selector and probe without model weights.
// This tiny backend rejects any prediction fed in place of the forced history.
#include "check.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
using namespace bmlx;

constexpr int nodes=4, layers=40, top=8, LLAMA_PROCESS_TYPE_DECODE=1;
using llama_token=int;
struct Cluster {
    bool local=true, grouped=false, reuse=false;
    unsigned sequence=0;
    uint64_t avoided=0, requests=0;
    double barrier=0;
    std::array<unsigned,nodes> calls{};
};
static Cluster cluster;
static double now() {return 0;}
struct llama_vocab {} vocab;
struct llama_model {};
struct llama_context {};
struct Params {int n_seq_max,n_ctx,n_batch,n_ubatch,n_threads,n_threads_batch;};
struct Batch {int n=0, lanes[4], tokens[4], positions[4];};
static Batch current;
static llama_vocab *llama_model_get_vocab(llama_model*) {return &vocab;}
static int llama_vocab_n_tokens(const llama_vocab*) {return 8;}
static bool llama_vocab_is_eog(const llama_vocab*,int id) {return id==7;}
static Params llama_context_default_params() {return {};}
static llama_context *llama_init_from_model(llama_model*,Params) {return new llama_context;}
static Batch *llama_batch_ext_init(llama_context*) {return new Batch;}
static void llama_batch_ext_free(Batch *b) {delete b;}
static void llama_free(llama_context *c) {delete c;}
static int llama_tokenize(const llama_vocab*,const char *p,int,int *tokens,int,bool,bool) {
    tokens[0]=p[0]=='C'?1:p[0]=='E'?2:p[0]=='D'?3:4;
    tokens[1]=tokens[2]=0;
    return 3;
}
static int llama_token_to_piece(const llama_vocab*,int id,char *p,int,int,bool) {
    p[0]=char(id);
    return 1;
}
static void llama_batch_ext_clear(Batch *b) {b->n=0;}
static int llama_batch_ext_add_token(Batch *b,int s,int t) {
    int i=b->n++;
    check(i<4,"batch overflow");
    b->lanes[i]=s;
    b->tokens[i]=t;
    return i;
}
static bool llama_batch_ext_set_pos(Batch *b,int i,int *p) {b->positions[i]=*p;return true;}
static bool llama_batch_ext_set_output_logits(Batch*,int,bool) {return true;}
static int llama_process(llama_context*,int,Batch *b) {
    static int prompts[4]={};
    for (int i=0;i<b->n;++i) {
        int lane=b->lanes[i], pos=b->positions[i];
        if (pos==0) prompts[lane]=b->tokens[i];
        if (pos>=3) check(b->tokens[i]==prompts[lane]+pos-3,"wrong history in model input");
    }
    current=*b;
    cluster.sequence+=b->n*layers*top;
    return 0;
}
static float *llama_get_logits_ith(llama_context*,int row) {
    static float scores[8];
    int step=current.positions[row]-2;
    scores[0]=scores[1]=2;
    scores[7]=step==0?3:0;
    if (step==1 && std::getenv("SHIFT")) scores[1]=2.01f;
    if (step==2 && std::getenv("NAN_SCORE")) scores[4]=std::numeric_limits<float>::quiet_NaN();
    return scores;
}

#define BMLX_SUITE_FIXTURE
#include "suite.hpp"
int main() try {
    run_suite(nullptr,cluster);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 2;
}
