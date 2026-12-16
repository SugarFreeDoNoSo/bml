#pragma once
#include "proyecciones.hpp"
struct Weights {
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model{nullptr,llama_model_free};
    Resident resident; // destroyed before model
    Config cfg{};
    uint64_t wsLimit=0;
    const llama_vocab *vocab=nullptr;
    double loadStart=0;
    std::string filename;
    void configure(const std::string &id){
        cfg=select_config(id);
        filename="model/"+cfg.name;
        std::error_code ec;
        if(fs::file_size(fs::path(filename),ec)!=cfg.fileBytes || ec)
            throw std::runtime_error("Falta "+cfg.name+" o su tamaño no coincide.");
        if(cfg.ternary && mode=="avx2")mode="ggml";
        wsLimit=tune_worker(cfg);
    }
    void start(){
        loadStart=now();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        mp.load_mode=LLAMA_LOAD_MODE_NONE;
        mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
#ifndef LLAMA_PURO
        // The dense BMLX dot product expects the GGUF row layout.
        mp.use_extra_bufts=false;
#endif
        model.reset(llama_model_load_from_file(filename.c_str(),mp));
        check(bool(model),"No se pudo cargar el modelo local en RAM.");
        vocab=llama_model_get_vocab(model.get());
        check(vocab && llama_vocab_n_tokens(vocab)==248320,"Vocabulario incompatible.");
        const char *tmpl=llama_model_chat_template(model.get(),nullptr);
        check(tmpl && std::strstr(tmpl,"enable_thinking") && std::strstr(tmpl,"<|im_start|>assistant"),
              "Plantilla de chat incompatible.");
        init_dense(model.get(),cfg);
        resident.take(model.get(),filename);
    }
};
