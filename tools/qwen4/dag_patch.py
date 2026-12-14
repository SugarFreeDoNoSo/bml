"""Replace the Qwen4Exp text trunk in the disposable native build."""
from pathlib import Path
import sys

src = Path(__file__).resolve().parent
model = Path(sys.argv[1]) / "src/models/qwen4exp.cpp"
code = model.read_text()
start = code.index("llama_model_qwen4exp::graph::graph(const llm_graph_params & params)")
end = code.index("llama_model_qwen4exp::graph_mtp::graph_mtp", start)
body = code[start:end]
first = body.index("    for (int il = 0; il < n_layer; ++il)")
last = body.index("    // the MTP head reads", first)
body = body[:first] + (src/"dag_lower.inc").read_text() + body[last:]
for old, new in (
    ("if (hparams.ple_n_heads > 0) {", "const auto &plan=bmlx_dag::program;\n    if (plan.ple()) {"),
    ("= build_inp_out_ids();", "= plan.stage==1 || (plan.stage==3 && n_outputs==0) ? nullptr : build_inp_out_ids();"),
    ("res->t_logits = cur;", "res->t_logits = plan.stage==2 ? bmlx_dag::reply(ctx0,cur) : cur;"),
):
    if body.count(old) != 1:
        raise SystemExit("unexpected pinned Qwen4 graph")
    body = body.replace(old, new)
# Construct the optional shared branch early and register its final tensor
# for the dispatch/join pair. Preserve the baseline construction order otherwise.
begin = code.index("    ggml_tensor * moe_out =", code.index("::graph::build_layer_ffn("))
shared = code.index("        ggml_tensor * ffn_shexp =", begin)
stop = code.index("        cur = ggml_add(ctx0, moe_out, ffn_shexp);", shared)
hook = """    extern bool bmlx_overlap();
    extern void bmlx_shared(ggml_cgraph *, ggml_tensor *, int);
    auto make_shared = [&]() {
""" + code[shared:stop] + """        return ffn_shexp;
    };
    ggml_tensor * staged = nullptr;
    if (bmlx_overlap()) {
        GGML_ASSERT(model.layers[il].ffn_up_shexp);
        staged = make_shared();
        bmlx_shared(gf,staged,il);
    }
"""
tail = code[end:begin] + hook + code[begin:shared] + (
    "        ggml_tensor * ffn_shexp = staged ? staged : make_shared();\n" + code[stop:])
model.write_text((src/"dag_plan.hpp").read_text().replace("#pragma once", "") +
                 "\n" + code[:start] + body + tail)
