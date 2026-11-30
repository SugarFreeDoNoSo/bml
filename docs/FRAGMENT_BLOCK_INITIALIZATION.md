# Authenticated block initialization for the CPU fragment diagnostic

This local increment supports OpenSpec `fix-placeholders` 8.5.8. It changes test
harness code only. It does not close the task or replace the production worker,
shard format, inference defaults, or numerical contract.

The existing external F32 admission and single-frame execution tests remain
available as documented in `FRAGMENT_EXTERNAL_DIAGNOSTIC.md`. The new explicit
`blocked-v1` profile separates **verified weights loaded** from **execution
prepared**. It must never report model parity merely because initialization works.

The opt-in structural-sharing scheduler and its remaining complete-projection
limits are documented separately in `FRAGMENT_SCHEDULER_DIAGNOSTIC.md`. The
legacy execution limits below remain in force for `PrepareExecution`.

## Input and ownership

Use an already authorized local GGUF and a request JSON containing exactly:

```json
{
  "model_path": "/absolute/local/path/stories15M-f32.gguf",
  "sha256": "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a",
  "prompts": ["Hello", "Hi"],
  "context": 8,
  "generated_tokens": 2
}
```

The Stories15M source identified above has 98,357,920 bytes. Confirm size and SHA
locally before use. No command here downloads or transfers the model. The loader
requires F32, the current Llama/tokenizer profile, explicit prompts and a fixed
context for the entire run. It verifies source SHA before parsing and creates a
private read-only snapshot; no worker opens the caller's original model path.

The trusted coordinator derives row-major F64 projections from that verified
snapshot and constructs a committed manifest. This binds the source SHA, fixed
context, worker role, complete logical shapes, assigned row ranges, ordered block
descriptors, payload hashes and byte/value ledgers. The expected commitment is
provided independently to each child, rather than accepted from the TCP stream.
This is authenticated derivation by the coordinator, not an independent worker
proof that arbitrary supplied matrices are the mathematical contents of a GGUF.

Role 0 owns all rows. Role 1 owns `[0, rows/2)` and role 2 owns `[rows/2, rows)`
for every projection. The two split workers receive and retain only their own
weights; they cannot request the other role after loading. Splitting only rows
preserves each dot product's column/accumulation order.

## Bounded protocol and resource accounting

The diagnostic uses child processes and loopback TCP. PID handshake checks the
child just spawned. Canonical framed JSON consists of a manifest, ordered blocks
with acknowledgements, then an explicit commit. Identity, order, coverage, values
and byte totals must all agree before the weights-ready receipt. Any protocol
error is terminal; partial data never becomes execution-ready.

The new limits are explicit and coexist with the unchanged legacy initializer:

| Quantity | Limit |
|---|---:|
| Original source bytes | 128 MiB |
| Complete logical projection matrices | 128 |
| Sum of complete logical F64 projection values, before partition | 32 Mi values (256 MiB payload) |
| Rows per transmitted block | 32 |
| Values per transmitted block | 100,000 |
| Actual frame body | 2 MiB |
| Manifest body | 1 MiB |
| Blocks per worker | 4,096 |
| Aggregate framed initialization bytes | 768 MiB |
| Context / sampled IDs | 8 / 2 |
| KV payload per session | 1 MiB |

One row must fit a block; column slicing is unsupported. The logical-model quota
is checked before taking half a model, so partitioning cannot bypass the aggregate
limit. The receiver accounts for received bytes, not just the re-encoded payload.

This is **bounded preload and framed transmission**, not constant-memory
streaming. The coordinator still holds the native F32 model, expanded F64 matrices
and selected u64 block payloads; the receiver retains the committed owned weights.
Temporary snapshot/source buffers, JSON frames, vectors, allocator overhead and
any later graphs are additional. The payload quotas are not a measured RSS ceiling.
Initialization-only runs check roles sequentially to avoid three resident workers.
The existing production shards represent layer ranges and persisted execution
resources; reusing that format for row-level diagnostic weights would change its
contract, so this increment leaves it untouched.

## Reproduce initialization on Linux/WSL

Use a separate checkout/output directory and the pinned Rust toolchain. Determine
allowed CPUs first with `taskset -pc $$`; the CPU numbers below are examples only.
The explicit ignored test selects just this diagnostic, never all ignored tests.

```sh
export BML_PROBE_CONFIG=/absolute/path/request.json
export BML_PROBE_CPU0=0 BML_PROBE_CPU1=1
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-initialization-evidence
mkdir "$BML_PROBE_OUTPUT_DIR"
export CARGO_TARGET_DIR=/absolute/path/separate-fragment-target
cargo test -p bml-worker --test fragment_generation_diagnostic --locked \
  selected_external_gguf_block_initialization -- \
  --ignored --exact --nocapture --test-threads=1
```

Preserve `blocked-admission.json`, `blocked-initialization.json`, stdout/stderr,
exit status, source size/hash, git base and patch hash. The initialization report
contains manifests and worker receipts for roles 0/1/2. It explicitly reports no
prepared execution and no inference. Existing output files are never overwritten.
A failure remains a failing command and its rejection stage must be retained.

The entry point above is ready for the parent to coordinate in the existing
Windows/WSL environment. The trained Stories15M bytes are not available in this
executor and have not been downloaded, transferred or tested in this increment.

## Functional control and remaining execution boundary

For a single small functional control, use a new output directory and the existing
synthetic external F32 fixture, with its exact SHA in a request. Its 260-row output
projection requires several blocks even though the old joint frame was small.
Run:

```sh
cargo test -p bml-worker --test fragment_generation_diagnostic --locked \
  selected_external_gguf_blocked_functional_control -- \
  --ignored --exact --nocapture --test-threads=1
```

This executes each selected prompt once with the preloaded local evaluator, one
full worker and two workers owning disjoint row ranges. Every logit, confirmed KV
bit, prompt/generated ID, output byte and position must match. It does not repeat
the previous throughput benchmark or establish trained-model performance.
Embeddings, normalization, RoPE, attention and SwiGLU remain native coordinator
operations; this is hybrid causal inference.

Execution preparation is a separate, deliberately small control profile retaining
100,000 values per matrix, the legacy 2-MiB aggregate preparation cap, opcodes up
to 32 KiB, `GraphLimits::default()`, finite input/weight magnitude 4 and 100 million
steps per complete requested projection. Splitting transport blocks does not reset
that step budget. The new constructor compiles only the owned rows; it does not
materialize other workers' weights or plans.

Stories15M execution is still blocked under those contracts. The unchanged BML
matmul emitter implies `steps(r,c) = 2 + r*(10 + 1908*c)` for this harness template.
A single row of 288 columns needs 549,516 steps; a single row of 768 columns needs
1,465,356, exceeding the one-million-step graph limit. A 32,000-row head also far
exceeds 100 million cumulative steps even with individually bounded row graphs.
These structural checks do not inspect trained weights or measure inference.
Do not raise limits, split columns/restart accumulators, or report tokens/s to
conceal this boundary. A later execution design needs an explicitly reviewed
contract and numerical evidence before a trained-model generation measurement.
