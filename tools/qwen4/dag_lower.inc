    // The offline Rust program supplies operation types, dependencies and placement.
    // Each value is an HC stream or a narrow tensor with an optional injection gate.
    struct Value { ggml_tensor *x=nullptr; ggml_tensor *gate=nullptr; };
    std::vector<Value> values(plan.ops.size()+1);
    GGML_ASSERT(n_layer==40 && plan.ops.front().kind=='E');
    values[1].x=res_hc;
    bool entered=false;
    for (size_t reg=2;reg<=plan.ops.size();++reg) {
        const auto &op=plan.ops[reg-1];
        const int il=op.layer;
        if (!plan.owns(il)) continue;
        if (!entered && plan.stage==2) {
            // The cut must be a single residual edge between complete layers.
            GGML_ASSERT(il==plan.cut && (op.kind=='M' || op.kind=='P'));
            values.at(op.a).x=bmlx_dag::input(ctx0,res_hc);
        }
        entered=true;
        auto *src=values.at(op.a).x;
        GGML_ASSERT(src);
        const auto &w=model.layers[il];
        auto &out=values[reg];
        switch (op.kind) {
            case 'P':
                GGML_ASSERT(ple_emb && hparams.is_ple(il));
                out.x=build_ple(inp->get_recr(),ple_emb,src,il);
                break;
            case 'M':
            case 'F': {
                const auto mix=op.kind=='M' ?
                    build_hc_mix(src,w.hc_attn_norm,w.hc_attn_down,w.hc_attn_up,
                                 w.hc_attn_inject,w.hc_attn_down_inject,il) :
                    build_hc_mix(src,w.hc_ffn_norm,w.hc_ffn_down,w.hc_ffn_up,
                                 w.hc_ffn_inject,w.hc_ffn_down_inject,il);
                out={mix.cur,mix.inject};
                if (op.kind=='M') ggml_build_forward_expand(gf,out.x);
                break;
            }
            case 'L':
                GGML_ASSERT(hparams.is_recr(il));
                out.x=build_layer_attn_linear(inp->get_recr(),src,il);
                break;
            case 'Q':
                GGML_ASSERT(!hparams.is_recr(il));
                out.x=build_layer_attn(inp->get_attn(),mctx_hyb,inp_kpool,src,inp_pos,il);
                break;
            case 'X':
                out.x=build_layer_ffn(src,il);
                cb(out.x,"ffn_out",il);
                break;
            case 'R':
            case 'T': {
                auto *block=values.at(op.b).x;
                auto *gate=values.at(op.c).gate;
                GGML_ASSERT(block && gate);
                if (op.kind=='R' && il==n_layer-1 && plan.stage==3 && n_outputs==0) {
                    // Commit attention/recurrent state even when the last FFN
                    // and vocabulary head have no consumers in this block.
                    ggml_build_forward_expand(gf,block);
                    return;
                }
                if (op.kind=='R' && il==n_layer-1 && crop_before_nextn(inp_out_ids)) {
                    block=ggml_get_rows(ctx0,block,inp_out_ids);
                    gate=ggml_get_rows(ctx0,gate,inp_out_ids);
                    src=ggml_reshape_2d(ctx0,src,n_embd*hc,src->ne[2]);
                    src=ggml_get_rows(ctx0,src,inp_out_ids);
                    src=ggml_reshape_3d(ctx0,src,n_embd,hc,src->ne[1]);
                }
                out.x=build_hc_combine(src,block,gate,il);
                if (op.kind=='T') {
                    out.x=build_cvec(out.x,il);
                    cb(out.x,"l_last",il);
                    if (plan.stage==1 && il+1==plan.cut) {
                        // This stage ends at a transport operation, without a vocabulary head.
                        ggml_build_forward_expand(gf,bmlx_dag::exchange(ctx0,out.x));
                        return;
                    }
                }
                break;
            }
            case 'H':
                GGML_ASSERT(reg==plan.ops.size());
                res_hc=src;
                break;
            default: GGML_ABORT("invalid BMLX op");
        }
    }
    GGML_ASSERT(entered && plan.stage!=1 && plan.ops.back().kind=='H');
