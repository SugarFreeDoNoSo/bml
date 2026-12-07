"""Token-by-token CPU inference for the pinned 24-layer gpt-oss-20b checkpoint."""
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from bmlx_pack import CAP, HEADER
from bmlx_stage import LEVELS

REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
SHARDS = (
    "16d0f997dcfc4462089d536bffe51b4bcea2f872f5c430be09ef8ed392312427",
    "4fbe328ab445455d6f58dc73852b85873bd626986310abd91cd4d2ce3245eaea",
    "a18106b209e9ab35c3406db4f6f12a927364a058b21e9d1373d682e20674b303",
)
# Each record contains 15 whole rows of width 2880. No row straddles a record.
GROUPS = 15 * 90
RECORD = np.dtype([("header", "V12"), ("data", "u1", (15, 90, 17))])
LUT = np.array(LEVELS, dtype=np.float32)
assert RECORD.itemsize == HEADER.size + 17 * GROUPS <= CAP


def f32(bits):
    return (bits.astype("<u4") << 16).view("<f4")


class Weights:
    def __init__(self, root):
        self.tensors = {}
        for index, digest in enumerate(SHARDS):
            path = root / f"model-{index:05d}-of-00002.safetensors"
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"checkpoint mismatch: {path}")
                file.seek(0)
                size, = struct.unpack("<Q", file.read(8))
                header = json.loads(file.read(size))
            mapping = np.memmap(path, mode="r", dtype="u1")
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                start, end = entry["data_offsets"]
                dtype = {"BF16": "<u2", "U8": "u1"}[entry["dtype"]]
                self.tensors[key] = mapping[8+size+start:8+size+end].view(dtype).reshape(entry["shape"])

    def linear(self, name, x):
        return f32(self.tensors[name+".weight"]) @ x + f32(self.tensors[name+".bias"])


def pack_expert(weights, name, expert, path):
    planes = weights.tensors[name+"_blocks"][expert]
    scales = weights.tensors[name+"_scales"][expert]
    rows = len(scales)
    records = np.empty(rows // 15, dtype=RECORD)
    records["header"] = np.void(HEADER.pack(b"BMLX", 1, GROUPS))
    records["data"][..., :16] = planes.reshape(-1, 15, 90, 16)
    records["data"][..., 16] = scales.reshape(-1, 15, 90)
    records.tofile(path)
    return np.memmap(path, mode="r", dtype=RECORD)


def project_records(records, x):
    header = np.void(HEADER.pack(b"BMLX", 1, GROUPS))
    if not np.all(records["header"] == header):
        raise ValueError("invalid BMLX expert record")
    x = x.reshape(90, 32)
    result = np.empty(len(records)*15, dtype=np.float32)
    for i in range(0, len(records), 8):
        groups = records[i:i+8]["data"].reshape(-1, 90, 17)
        codes = groups[..., :16]
        scales = groups[..., 16]
        if np.any(scales == 255):
            raise ValueError("nonfinite MXFP4 scale")
        terms = LUT[codes & 15]*x[:, ::2] + LUT[codes >> 4]*x[:, 1::2]
        dots = np.ldexp(terms.sum(axis=-1), scales.astype(np.int32)-127)
        result[15*i:15*i+len(groups)] = dots.sum(axis=-1)
    return result


def norm(x, bits):
    return x * (1 / np.sqrt(np.mean(x*x) + np.float32(1e-5))) * f32(bits)


def rotary(x, position):
    pair = np.arange(32, dtype=np.float64)
    low, high = [32*math.log(4096/(b*2*math.pi))/math.log(150000) for b in (32, 1)]
    ramp = np.clip((pair-low)/(high-low), 0, 1)
    angle = position * (1-ramp+ramp/32) * 150000**(-pair/32)
    scale = 1 + .1*math.log(32)
    c, s = (scale*np.cos(angle)).astype("f4"), (scale*np.sin(angle)).astype("f4")
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a*c-b*s, b*c+a*s), axis=-1)


class Model:
    def __init__(self, weights, cache_dir):
        self.weights = weights
        self.cache_dir = cache_dir
        self.experts = {}

    def expert(self, name, index, x):
        key = (name, index)
        if key not in self.experts:
            path = self.cache_dir / f"{name}-{index}.bmlx"
            self.experts[key] = pack_expert(self.weights, name, index, path)
        return project_records(self.experts[key], x) + f32(self.weights.tensors[name+"_bias"][index])

    def forward(self, token, cache, position):
        if not 0 <= token < 201088 or not 0 <= position < 131072 or len(cache) != 24:
            raise ValueError("invalid token, position or KV layer count")
        tensors = self.weights.tensors
        x = f32(tensors["model.embed_tokens.weight"][token])
        updated = []
        for layer in range(24):
            prefix = f"model.layers.{layer}."
            a = norm(x, tensors[prefix+"input_layernorm.weight"])
            attn = prefix+"self_attn."
            q, k, v = [self.weights.linear(attn+p+"_proj", a).reshape(-1, 64) for p in "qkv"]
            previous = cache[layer]
            expected = min(position, 128) if layer % 2 == 0 else position
            if len(previous) != expected:
                raise ValueError("KV cache does not match position")
            pairs = [*previous, (rotary(k, position), v)]
            if layer % 2 == 0:
                pairs = pairs[-128:]
            updated.append(pairs)
            keys, values = map(np.stack, zip(*pairs))
            scores = np.einsum("hgd,thd->hgt", rotary(q, position).reshape(8, 8, 64), keys)/8
            sinks = f32(tensors[attn+"sinks"]).reshape(8, 8, 1)
            peak = np.maximum(scores.max(axis=-1, keepdims=True), sinks)
            probs = np.exp(scores-peak)
            probs /= probs.sum(axis=-1, keepdims=True) + np.exp(sinks-peak)
            context = np.einsum("hgt,thd->hgd", probs, values).ravel()
            x += self.weights.linear(attn+"o_proj", context)
            a = norm(x, tensors[prefix+"post_attention_layernorm.weight"])
            router = self.weights.linear(prefix+"mlp.router", a)
            selected = np.argsort(-router, kind="stable")[:4]
            coefficients = np.exp(router[selected]-router[selected[0]])
            coefficients /= coefficients.sum()
            for expert, c in zip(selected, coefficients, strict=True):
                base = prefix+"mlp.experts."
                both = self.expert(base+"gate_up_proj", expert, a)
                gate = np.minimum(7, both[::2])
                activated = gate*np.exp(-np.logaddexp(0, -1.702*gate))*(1+np.clip(both[1::2], -7, 7))
                x += c*self.expert(base+"down_proj", expert, activated)
        x = norm(x, tensors["model.norm.weight"])
        head = tensors["lm_head.weight"]
        logits = np.concatenate([f32(head[i:i+512]) @ x for i in range(0, len(head), 512)])
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        return logits, updated
