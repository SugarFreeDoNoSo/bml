# Rust resident projection benchmark

The release example reads the existing index and each BMLX record by its indexed range, validating shape, completeness and the 24 KiB bound. It preloads one expert projection at a time. For both modes the same kernel decodes MXFP4 groups, accumulates FP64 row partials and merges blocks in index order. Batches contain one or up to eight unchanged records. Each run uses one Rust worker thread and local channels. Python orchestrates RMSNorm, routing, biases, activation and residual combination, and checks the two complete layer-0 outputs against the independent FP32 reference.

```sh
cargo build --release --locked -p bml-worker --example bmlx_projection
OPENBLAS_NUM_THREADS=1 python3 tools/check_bmlx_20b_layer.py /tmp/bmlx-full-layer-20b-v2 --rust-worker target/release/examples/bmlx_projection
cargo test --locked -p bml-worker --example bmlx_projection
```

Use the directory produced by the local-layer preparation procedure. For one full projection, the Rust CLI also accepts PACK TENSOR EXPERT ROWS and reads a JSON activation vector from stdin. The results include one untimed-for-reporting warm-up and five measured rounds with alternating order. Each projection checks bitwise equality for all actual and replay outputs in every round.

Hot compute times cover resident kernel execution and allocation of the per-block partials. The dispatch/gather control uses the same worker creation, channel messages, partial-vector copying, ordered assembly and thread join with cached partials. Combined wall time executes real kernels and gathers their output. These independent observations have different memory and scheduling behavior and are not additive. They exclude process launch, index parsing, preload, nonprojection layer operations and reference work. The RSS in the JSON belongs to the Python checker and excludes child worker RSS. Acquisition values are provenance from the prior local checkpoint preparation.

## Results

Intel Xeon Platinum 8573C, x86-64, Rust 1.98.1 release. Each value below is the median over five rounds of the sum of the eight projection times in that round, in milliseconds. Hot compute is measured once per round and shared across the two comparisons.

| Input | Blocks per dispatch | Dispatches | Hot compute | Dispatch/gather control | Combined |
|---|---:|---:|---:|---:|---:|
| A | 1 | 2160 | 73.584 | 2.264 | 97.281 |
| A | 8 | 272 | 73.584 | 2.189 | 81.872 |
| B | 1 | 2160 | 84.172 | 3.029 | 106.588 |
| B | 8 | 272 | 84.172 | 2.701 | 81.002 |

For A's gate/up projection of expert 4 alone, the 360 indexed blocks gave 360 or 45 dispatches. Median hot compute was 12.040 ms. The control measured 0.311 / 0.239 ms, and combined wall time measured 15.257 / 14.891 ms. Across the full MoE sublayer, both modes retained ordered routes (4, 9, 21, 26) and (13, 6, 1, 29), with maximum output errors 0.000401176 and 0.000329821 against FP32. All 2880 elements of each residual output and each pre-residual contribution passed the predeclared tolerance. Raw per-projection samples are in rust-projection-results.json.

## Request arithmetic and decision

At USD 0.20 per million requests, the uncredited request component for one 2160-block layer evaluation is USD 0.000432. Grouping within each projection would give 272 invocations, or USD 0.0000544, if a future cloud experiment used the same dispatch rule. Grouping alone does not reduce S3 range reads. These figures omit duration, retries, S3, logs, transfer and retained storage. Free-tier credits can change the invoiced request line. Source: [AWS Lambda pricing](https://aws.amazon.com/lambda/pricing/).

A small cloud canary could answer a separate question: how much measured time belongs to invocation and a single range GET. The present single-worker local measurements do not establish cloud fan-out latency or token throughput. Defer a full cloud layer run until the operator-configured aggregate budget guard, a conservative all-in bound including cleanup, and separate authorization are in place. Begin any authorized canary at concurrency one as specified in the Ohio design.
