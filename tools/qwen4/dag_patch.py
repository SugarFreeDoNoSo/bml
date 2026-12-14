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
    ("= build_inp_out_ids();", "= plan.stage==1 ? nullptr : build_inp_out_ids();"),
    ("res->t_logits = cur;", "res->t_logits = plan.stage==2 ? bmlx_dag::reply(ctx0,cur) : cur;"),
):
    if body.count(old) != 1:
        raise SystemExit("unexpected pinned Qwen4 graph")
    body = body.replace(old, new)
model.write_text((src/"dag_plan.hpp").read_text().replace("#pragma once", "") +
                 "\n" + code[:start] + body + code[end:])
