"""FP32 full-prefix oracle; uses OpenAI's pinned attention, RoPE, SwiGLU and MXFP4 decoder."""
import subprocess
import sys

import numpy as np

ORACLE_REVISION = "277020131d524f06bed5f66b694a92ed7f6e5224"


def evaluate(directory, source, ids):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=source, text=True)
    if revision != ORACLE_REVISION or dirty:
        raise ValueError("expected clean pinned openai/gpt-oss reference source")
    sys.path.insert(0, str(source.resolve()))
    import torch
    import torch.nn.functional as F
    from gpt_oss.torch.model import AttentionBlock, ModelConfig, RMSNorm, swiglu
    from gpt_oss.torch.weights import Checkpoint

    class ExpertSlice(Checkpoint):
        """Feed just the selected expert's source planes into the upstream decoder."""
        def _get_tensor(self, name):
            return super()._get_tensor(name)[self.expert]

    weights = Checkpoint(str(directory), torch.device("cpu"))
    sliced = ExpertSlice(str(directory), torch.device("cpu"))
    get = weights.get
    config = ModelConfig(num_hidden_layers=24, num_experts=32)
    with torch.inference_mode():
        x = get("model.embed_tokens.weight")[ids].float()
        for layer in range(24):
            prefix = f"model.layers.{layer}."
            attention = AttentionBlock(config, layer).float()
            base = prefix+"self_attn."
            attention.norm.scale.copy_(get(prefix+"input_layernorm.weight"))
            attention.sinks.copy_(get(base+"sinks"))
            for suffix in ("weight", "bias"):
                getattr(attention.qkv, suffix).copy_(torch.cat([get(base+p+"_proj."+suffix) for p in "qkv"]))
                getattr(attention.out, suffix).copy_(get(base+"o_proj."+suffix))
            x = attention(x)
            norm = RMSNorm(2880)
            norm.scale.copy_(get(prefix+"post_attention_layernorm.weight"))
            h = norm(x)
            router = prefix+"mlp.router."
            scores, selected = F.linear(h, get(router+"weight").float(), get(router+"bias").float()).topk(4)
            mixing = scores.softmax(dim=-1)
            residual = torch.zeros_like(x)
            for expert in selected.unique().tolist():
                positions, slots = torch.where(selected == expert)
                sliced.expert = expert
                v = h[positions]
                for proj in ("gate_up_proj", "down_proj"):
                    name = prefix+"mlp.experts."+proj
                    matrix = sliced._get_mxfp4_tensor(name+"_blocks", name+"_scales",
                                                      dtype=torch.float32, rows_per_chunk=8192)
                    v = F.linear(v, matrix, get(name+"_bias")[expert].float())
                    if proj == "gate_up_proj":
                        v = swiglu(v)
                residual[positions] += v*mixing[positions, slots, None]
            x += residual
        norm = RMSNorm(2880)
        norm.scale.copy_(get("model.norm.weight"))
        h = norm(x)
        head = get("lm_head.weight")
        outputs = torch.cat([F.linear(h, rows.float()) for rows in head.split(512)], dim=-1)
        result = outputs.numpy()
        if result.shape != (len(ids), 201088) or not np.isfinite(result).all():
            raise ValueError("invalid reference logits")
        return result
