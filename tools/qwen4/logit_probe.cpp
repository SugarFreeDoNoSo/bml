// Optional Linux parity probe. Link only the diagnostic coordinator with
// -Wl,--wrap=llama_get_logits_ith. Keep all disk I/O out of speed trials.
#include <llama.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

extern "C" float *__real_llama_get_logits_ith(llama_context *,int32_t);

extern "C" float *__wrap_llama_get_logits_ith(llama_context *ctx,int32_t i) {
    auto *p=__real_llama_get_logits_ith(ctx,i);
    const char *path=std::getenv("BMLX_LOGIT_DUMP");
    if (!p || !path) return p;
    const auto *vocab=llama_model_get_vocab(llama_get_model(ctx));
    const size_t n=llama_vocab_n_tokens(vocab);
    static FILE *stream=std::fopen(path,"wb");
    if (!stream || std::fwrite(p,sizeof(float),n,stream)!=n || std::fflush(stream)!=0)
        std::abort();
    return p;
}
