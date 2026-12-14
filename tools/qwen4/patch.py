"""Install the optional BMLX MoE operator in the pinned, disposable llama.cpp checkout."""
from pathlib import Path
import sys

source = Path(sys.argv[1]) / "src/llama-graph.cpp"
code = source.read_text()
needle = "    ggml_tensor * experts = cache.slots == nullptr ?"
hook = """    // BMLX: keep routing, mixing, shared experts and attention on the host.
    extern bool bmlx_enabled();
    extern ggml_tensor * bmlx_dispatch(ggml_context *, ggml_tensor *, ggml_tensor *, int);
    const bool remote = arch == LLM_ARCH_QWEN4EXP && bmlx_enabled();
    if (remote) {
        GGML_ASSERT(n_expert == 256 && n_expert_used == 8 && n_embd == 2048);
        GGML_ASSERT(type_op == LLM_FFN_SILU && !weight_before_ffn && !cache.slots);
        GGML_ASSERT(!up_exps_b && !gate_exps_b && !gate_up_exps_b && !down_exps_b);
        GGML_ASSERT(!cparams.moe_random_routing);
    }
    ggml_tensor * experts = remote ? bmlx_dispatch(ctx0, cur, selected_experts, il) :
        cache.slots == nullptr ?"""
if hook not in code:
    if code.count(needle) != 1:
        raise SystemExit("unexpected source revision")
    source.write_text(code.replace(needle, hook))
