# Explicit native CPU projection diagnostic

This is a local, opt-in preparation for OpenSpec `fix-placeholders` 8.5.8 on
`54d77b4b817dda76a59b92a3e618e4e9cf05f45d`. It changes test harnesses and their
development dependencies only. It does not close 8.5.8, implement a complete
symbolic DAG under `bml-inference-pipeline` 8.6, or change production defaults.
The block, structural-sharing and parameterized BML diagnostics remain available
with their original contracts and quotas. See `FRAGMENT_BLOCK_INITIALIZATION.md`,
`FRAGMENT_SCHEDULER_DIAGNOSTIC.md` and `FRAGMENT_PARAMETERIZED_PLAN.md`.

## Numerical reference and explicit selection

`native-f64-left-fold-v1` is a different execution backend, selected only by an
exact ignored native test and the distinct `PrepareNativeExecution` / `RunNative`
test protocol. There is no automatic fallback from a failed symbolic execution.
Every projection, including Q/K/V/O, FFN gate/up/down and the output head, uses
this native backend. The coordinator retains embeddings, RMSNorm, RoPE, attention
and SwiGLU. The test process worker is not the production `bml-worker` daemon.

The CLI's ordinary GGUF path is `run_from_gguf -> InferenceCompiler::open_mapped
-> forward_cached -> matmul_f64`. The last routine is private. Its public
`project_rows` interface owns the compiler's model weights and cannot consume the
worker's independently owned blocks. The diagnostic therefore duplicates only
its literal row fold:

```rust
input.iter().zip(row_f32)
    .fold(0.0, |sum, (&x, &w)| sum + x * f64::from(w))
```

Rows are independent; columns remain ordered. The accumulator starts at positive
zero, inputs and sums are F64, weights are exact F32 widened to F64, and product
and addition remain separate. There is no column split, reduction reassociation,
requested FMA, or reuse of numeric outputs for repeated weight patterns. Unit
adversaries distinguish FMA, changed accumulation order, premature F32 activation
casts, signed zero, and subnormals. Nonfinite inputs/results fail and invalidate
the engine. Native inputs are arbitrary finite F64; this is explicitly different
from the bounded BML input/accumulator contract. Weight admission still requires
finite exact F32 values with magnitude at most 4.

The independent full-model oracle calls the actual `open_mapped -> forward_cached`
implementation, with its own KV cache, on the same verified private snapshot.
It does not use the candidate's row callback. The coordinator's loaded F32 path
uses `forward_cached_with_projection` with the remote callback. Exact bit
comparisons cover every vocabulary logit, committed KV entry, input and generated
ID, output byte and confirmed position. Head selection uses `output_weight_name`,
including the compiler's tied-embedding fallback. The CLI itself was also run
with the small fixture, prompts ABA/BAB, `--num-tokens 2 --temp 0 --context-size 7`.
Its text output is only an entry-point check; it does not expose logits or KV.

## Identity, ownership and bounded execution

The original authenticated block initializer is reused. A trusted coordinator
derives weights from the SHA-256-pinned source snapshot and provides each child
its manifest commitment independently of the TCP stream. This binds source,
context, role, full shapes, assigned row ranges, ordered payloads and hashes. It
is an integrity/ownership protocol for local children, not TLS or an independent
proof by the worker that arbitrary blocks derive from a GGUF.

Role 0 owns every row. Roles 1/2 own consecutive complementary halves. The worker
revalidates the complete manifest and owned blocks when preparing native
execution. A distinct generation identity and monotonically increasing request
ID reject stale, repeated or mismatched protocol messages. The client checks PID,
profile, shape, exact coverage, finite output bits and all MAC counters. Each
numeric request has `repeats == 1`. Reusing weights for the next token is allowed;
replaying an old request identity is not. Errors are terminal and do not expose
partial projection results.

| Quantity | Bound / meaning |
|---|---:|
| Source / total logical projection payload | 128 MiB / 32 Mi F64 values |
| Complete logical rows / columns | 32,768 / 4,096 |
| Rows / values per authenticated block | 32 / 100,000 |
| Complete logical MACs per projection | 32 Mi |
| Cumulative logical MACs per engine lifetime | 256 Mi |
| Numeric repetitions per request | Exactly 1 |
| Projection events per session | 2,048 |
| Scratch / returned numeric output | At most 16 KiB / 256 KiB |
| Progress records / matrices | At most 4,096 / 128 |
| Frame / manifest body | 2 MiB / 1 MiB |
| Aggregate initialization wire bytes per worker | 768 MiB |
| Context / sampled IDs per prompt | At most 8 / 2 |
| Coordinator KV payload per session | At most 1 MiB |

The full logical projection is reserved for every role before computation, so
halving rows does not halve the admission charge. Actual MACs separately count
only owned rows. The ledger survives subsequent prompts and never silently
resets. Preparation scans and validates every owned F32 weight but performs no
MACs; it has separate timing/count fields. Complexity is O(owned rows * columns)
per request and O(owned weights) for preparation. One MAC here is a native
multiply followed by an addition, not a scalar BML application or expanded RPN
instruction. The earlier 9,225,600,000 head figure counts expanded RPN steps,
including dispatch/index work, and is not FLOPs. Its limits are unchanged.

Workers retain their immutable u64 weight payload and one reusable F32 row.
Inputs, outputs and progress are bounded per request and are not cached. Workers
have no token/session/KV state. The coordinator allocates a fresh KV cache for
each prompt. The full worker is stopped before the pair is created. This is
bounded preload, not constant-memory tensor streaming: the coordinator also
holds the F32 model, F64 projection matrices, selected plans, mapped reference
and evidence vectors. Snapshot/source buffers, JSON frames, metadata and
allocator overhead are additional; these payload limits are not an RSS or
hardware-cache guarantee. No PMU measurement is claimed.

For documented Stories15M dimensions (six layers, hidden 288, FFN 768, vocabulary
32,000), the trunk costs 5,971,968 MACs per position and the head costs 9,216,000
per sampled ID. Two context-8 prompts and at most two sampled IDs each require
at most 132,415,488 logical MACs, below 268,435,456. Actual tokenization and
source admission must still pass. This is a cost bound, not trained-model parity.

## Controls and evidence scope

The synthetic full-vocabulary GGUF has one layer, hidden 288, FFN 768, six
attention/KV heads, context 8 and 32,000 vocabulary entries. It is 78,799,168 bytes,
SHA-256 `88c4a9d8ffd75d54ef0d57d30b666ca75416d2d2f3c68262c3e19ee8ee065843`.
Its dense head repeats eight row patterns; all 32,000 rows and 9,216,000 MACs are
nevertheless computed. Equal halves mean this large fixture alone cannot detect
swapping equal numeric halves. A separate small asymmetric GGUF control covers
actual TCP recombination with distinguishable halves. It does not alter the
large fixture or its preserved evidence.

The full-head control compares 32,000 native reference logits against one full
worker and two half workers. The complete synthetic generation compares ABA/BAB
through prefill and decode, 128,000 logits per worker mode in total, with exact
KV parity. ABA samples `[7, 2]` and contributes one new token; BAB samples `[1, 1]`
and contributes zero because 1 is BOS and 2 is EOS. Both have a decode stage.
The original small fixture samples `[69, 69]` and `[1, 69]`, contributing two and
one new tokens. Prompt/BOS/EOS are never counted as new output tokens.

The 16,992-byte asymmetric control has SHA-256
`2c78d36d10a6b2348ac6431bad7808d6b3f89bc0f7b6bf929c7d2cf2de0dadf3`.
Its head outputs are strictly increasing on the probe input and the two TCP
halves have different output hashes. Both complete-model prompts sample
`[259, 259]` (two new tokens each); all 1,040 logits and 176 committed KV values
per worker mode match the independent local reference exactly. These are raw
byte tokens from a synthetic vocabulary, not meaningful trained-model text.

The initial full-head attempt failed with child EAGAIN and parent Broken pipe.
It is retained as a failure. Sequential peer-plan construction/loading could
leave the first child idle at its unchanged 10-second socket deadline; the old
log does not conclusively identify the failing phase. The harness now builds
both plans before starting children and concurrently performs load and immediate
prepare for each peer, with separate durable Loaded/Prepared checkpoints. The
full-head and full-generation controls passed with this ordering and unchanged
socket deadlines. A later timeout must still be recorded as a failure.

These controls use one measurement, without throughput repetitions. They record
same-host monotonic compute intervals, worker CPU time/affinity, RPC/barrier,
slowest fragment and recombination. Interval overlap alone is not proof of
simultaneous CPU use. Only the worker package is optimized in the commands below;
the compiler/reference dependency is not equally optimized. Session latency
also includes diagnostic copies and evidence writes. No speedup, production
tokens/s, aggregate capacity, or cache-residency conclusion follows.

## Reproduce locally and on the already authorized Windows/WSL host

Apply the single consolidated patch to a separate clean worktree at the exact
base above. Verify its externally supplied SHA-256 and size, then `git apply
--check` before `git apply`. Do not stack it on earlier block/plan patches: it
already contains them. Keep the original worktrees/evidence. The patch includes
only code/docs and development dependencies, not weights, binaries or run data.

Use the pinned Rust toolchain, an independent target and a fresh output directory
for every command. Inspect actual allowed CPUs with `taskset -pc $$`; 0/1 for
workers and 2 for the coordinator below are examples, not host assumptions.

```sh
export CARGO_TARGET_DIR=/absolute/path/independent-native-target
export BML_PROBE_CPU0=0 BML_PROBE_CPU1=1
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-native-full-head
mkdir "$BML_PROBE_OUTPUT_DIR"
cargo --config 'profile.test.package.bml-worker.opt-level=2' \
  test -p bml-worker --test fragment_generation_diagnostic --locked \
  synthetic_full_native_head_matches_cli_and_tcp_workers -- \
  --ignored --exact --nocapture --test-threads=1
```

Use the same command with fresh output directories for
`synthetic_full_native_model_generation` and `synthetic_asymmetric_native_generation`.
For the original small fixture, unset `BML_PROBE_CONFIG` and select
`selected_external_gguf_native_generation`. Never run blanket `--ignored` because
that also selects protocol child helpers.

For the real pilot, use only the Stories15M F32 file already verified on Windows:
98,357,920 bytes, SHA-256
`61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`.
Verify it again locally; do not download or substitute another file. Create a
private request JSON with the actual local WSL path:

```json
{
  "model_path": "/absolute/local/path/stories15M-f32.gguf",
  "sha256": "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a",
  "prompts": ["Hello", "Hi"],
  "context": 8,
  "generated_tokens": 2
}
```

```sh
export BML_PROBE_CONFIG=/absolute/path/request.json
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-stories-native-generation
mkdir "$BML_PROBE_OUTPUT_DIR"
taskset -c 2 cargo --config 'profile.test.package.bml-worker.opt-level=2' \
  test -p bml-worker --test fragment_generation_diagnostic --locked \
  selected_external_gguf_native_generation -- \
  --ignored --exact --nocapture --test-threads=1
```

Preserve stdout/stderr and the actual exit status as well as admission, Loaded/
Prepared checkpoints, local reference, every prefill/decode stage JSON and
`native-generation.json`. Source identity, actual prompt IDs, sampled IDs,
committed KV and complete logits are in those files. The local reference runs
first, followed by one preloaded worker, then two preloaded workers, using the
same prompts and fresh KV in each session. Any admission, transport, numeric or
parity error must remain a failing result; do not change tolerances, timeouts or
quotas or fall back to the fixture after a real-model failure.

Ordinary regression entry points are:

```sh
cargo test -p bml-worker --test fragment_native_contracts --locked
./scripts/check.sh origin/master
```

The trained file has not been acquired or executed in this executor. The recipe
is ready for a separately coordinated WSL run, not a claim that it passed there.
Two physical hosts, a larger trained model, a complete symbolic DAG and measured
multi-session capacity remain outside this result. No task checkbox is changed.
