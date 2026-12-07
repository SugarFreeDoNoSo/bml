# Local projection check

From the repository root, choose an unused temporary output directory. Python 3 runs the local worker. The independent reference also needs NumPy. The shard URL pins the checkpoint revision. Each HTTP response must be 206 with the exact requested range.

```sh
shard=https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee/model-00000-of-00002.safetensors
python3 tools/bmlx_pack.py "$shard" model.layers.0.mlp.experts.gate_up_proj /tmp/bmlx-routed-check --expert 4 --count 1530
python3 tools/check_bmlx_20b_projection.py /tmp/bmlx-routed-check
python3 -m unittest discover -s tools -p 'test_bmlx*.py'
```

The deterministic activation has 2880 elements. The checker reads the 32 BF16 router rows and biases, compares the scalar router with NumPy, then uses the first selected expert. The CLI computes 17 full-width dot products on raw MXFP4 weights with F64 accumulation. The independent NumPy reference fetches source bytes directly, derives E2M1 values arithmetically and multiplies the resulting matrix. Both checks require absolute tolerance 0.001 and relative tolerance 0.01. The projection excludes the expert bias, activation, down projection and combination of experts.

One local run returned ordered IDs 4, 29, 26, 13 and zero maximum absolute discrepancy for both router logits and projection. Worker ranges measured 24560 and 1474 bytes including 12 header bytes each. The payload was 26010 bytes, padding zero and the external index 572 bytes. The SHA-256 of the packed file was 631907f7e6b19aed1ac06363daf9931da7dfcfe9a55af070f1456bf9600c7553. A local stage call took 25.268129 ms with process peak RSS 33572 KiB on Linux. Timing covers index reading, planning, transport, dispatch and assembly. RSS covers the process lifetime. Neither isolates per-worker memory, covers network acquisition, nor measures token latency. Reference HTTP response bodies totalled 232642 bytes including shard metadata.

The stage consumes full indexed blocks over the declared row span. New indexes carry groups per row. With a legacy index, the caller supplies the original input width via the activation. A result key scopes the partition to the index digest and invocation inputs. The local barrier checks row coverage as well as partition IDs. Retries with matching finite partials are idempotent, and a conflict aborts the stage.

`--batch-size N` limits a dispatch barrier to N blocks. `batches` records
caller wall time and serialized bytes from submission through receipt of each
batch; `elapsed_ns` also includes planning and deterministic assembly.
On 2026-12-07 the pinned 1530-group slice above returned one two-block batch:
3,047,843 ns, 26,034 serialized bytes (24 header, 26,010 payload), zero
padding, 572 index bytes, and 52,028 KiB process peak RSS. Stage time was
3,695,844 ns. Both projection and router maximum errors were zero against
the independent checker; top four IDs were `[4, 29, 26, 13]`. This measures
17 rows of one projection, not a layer or a complete token.

For full layer parity, use the same activation and checkpoint, gather gate/up and down projections and biases for all four selected experts, apply the checkpoint's gated activation and top-k mixing, and compare the full output vector against an independent model implementation with the declared tolerance. Four experts alone require 52,876,800 encoded weight bytes for these two projections, excluding bias and router. The current check exercises one routed projection slice. Full-layer and token-level timing remain pending.
