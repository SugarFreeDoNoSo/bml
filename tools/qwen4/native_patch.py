"""Specialize the disposable, pinned backend for a single BMLX graph image."""
import sys
from pathlib import Path

src = Path(sys.argv[1]) / "src"
loader = src / "llama-model-loader.cpp"
code = loader.read_text()
begin = code.index("    if (!fname.empty()) {\n        // Load the main GGUF")
main = code.index("        metadata = metadata_ptr.get();", begin)
split = code.index("        auto paths = splits;", main)
end = code.index("    n_kv      = gguf_get_n_kv(metadata);", split)
code = (code[:begin] + """    (void)load_mtp;
    if (!fname.empty() && !file && !meta && splits.empty()) {
        ggml_context * ctx = nullptr;
        extern gguf_context * bmlx_read_core(const char *, ggml_context **);
        metadata_ptr.reset(bmlx_read_core(fname.c_str(), &ctx));
""" + code[main:split] + """    } else {
        throw std::runtime_error("BMLX graph image required");
    }

""" + code[end:])
loader.write_text(code.replace('llama_file_version_name(fver)', '"BMLXQ4G1"'))

model = src / "models/qwen4exp.cpp"
code = model.read_text()
begin = code.index("        layer.ffn_down_exps = create_tensor(")
end = code.index("        layer.ffn_gate_inp_shexp", begin)
if code[begin:end].count("create_tensor_gate_up_exps(") != 1:
    raise SystemExit("unexpected expert layout")
model.write_text(code[:begin] + "        (void)n_ff_exp; // remote expert bank\n" + code[end:])
