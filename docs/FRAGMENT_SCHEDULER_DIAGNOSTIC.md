# Bounded structural sharing in the fragment diagnostic

This local proposal supports OpenSpec `fix-placeholders` 8.5.8 on base
`54d77b4b817dda76a59b92a3e618e4e9cf05f45d`. It changes test harnesses and
development dependencies only. The task remains open: full trained-model BML
inference and validation between real hosts are not established here.

`blocked-v1` authenticates bounded weight loading. The additional, explicitly
selected execution profile is `exact-cse-adaptive-rows-v1`. Loaded weights and
prepared execution have distinct receipts. The legacy preparation command and
production worker, defaults, shard format and numerical contract are unchanged.

## What changes, and what does not

`tests/support/fragment_bounded_scheduler.rs` in `crates/worker` canonicalizes the
original bounded dot-step DAG by node kind and ordered child identities. Constant
nodes retain their original pool indices, even if two constants have equal bits.
It neither evaluates closed subexpressions to numbers nor folds constants, changes
column order, groups additions, resets accumulators or substitutes native data
arithmetic. `FAdd` and `FMul` still perform addressing only. The original
`CheckedMatmulFragment::validate_values` runs before every projection.

For this template, the checked implementation reduces 467 DAG nodes to 204 and
1,899 stored dot-step opcodes to 992. The complete compact matmul kernel occupies
12,132 opcode bytes, below the unchanged 32-KiB ceiling. These are code counts,
not speed, RSS or cache residency measurements.

The scheduler chooses at most 32 rows and 100,000 values per graph under
`GraphLimits::default()`. At width 288, at most three rows fit; at width 768,
one fits. It caches kernels by `(rows, columns)` and stages only slices of owned,
verified blocks into one reusable buffer. It does not recreate the legacy full
matrix initializer. With the two dense control shapes, the buffer has 20,928
payload bytes and two cached kernels have 24,264 opcode bytes in total; constants,
stack, preflight DAGs, objects, allocator overhead and resident weights are extra.
This does not prove that the working set fits L1.

The full logical quota remains **100,000,000 executed graph steps per projection
times repetitions**, before dividing ownership. Admission uses a conservative
one-row-graph cost for every logical row. That also covers extra graph boundaries
where 32-row transport blocks do not align with three-row execution slices.
Neither blocks, workers nor repeated RPC calls can reset the quota for a single
requested projection. Validation, parsing, hashing and native coordinator work
are additional CPU work, not included in this graph-opcode quota.

## Limits and first failures

Locations below are relative to the repository; symbol names are stable anchors.

| Boundary | Location | Limit and consequence |
|---|---|---|
| Source, model and prompt admission | `crates/worker/tests/support/fragment_model_admission.rs`: `Request`, `Prepared::open_blocked` | Regular source <=128 MiB, pinned SHA before parse, F32 Llama/tokenizer profile, two explicit prompts, fixed context 1..8, sampled IDs 1..2, KV payload <=1 MiB. |
| Model weight ownership | `crates/worker/tests/support/fragment_block_initialization.rs`: constants, `Plan::from_matrices`, `Receiver` | <=128 logical matrices and 32 Mi complete logical values before partition; roles 0/1/2 cover full/first/second rows. Exact source/context/role, ordered coverage, hashes and ledgers are committed. |
| Transport | Same file and `fragment_block_worker.rs`: `receive`, initialization exchange | <=32 rows, <=100,000 values/block; conservative JSON planner also limits a row to 99,669 values; actual frame <=2 MiB, manifest <=1 MiB, <=4,096 blocks/worker, aggregate initialization <=768 MiB. No column splitting. |
| Legacy execution admission | `fragment_compute_probe.rs`: `validate_initialization_inner`; `fragment_block_worker.rs`: `logical_shape_steps` | <=100,000 values per full matrix, joint preparation <=2 MiB, fixed 32-row graphs. FFN 768x288 fails the matrix cap; a Q chunk 32x288 needs 17,584,450 steps and fails default GraphLimits. These remain expected failures of the legacy profile. |
| Graph storage and execution | `crates/runtime/src/graph.rs`: `GraphLimits::default`; diagnostic `shape_profile`, `Engine::from_loaded` | <=100,000 stored ops, <=1,000,000 expanded steps, <=1,000,000 values including buffer/stack/constants; diagnostic opcode bytes <=32,768. Actual kernels are checked by `ValidatedGraph`, including equality with the estimated step count. |
| Numerical preflight | `crates/compiler/src/op_fragments.rs`: `CheckedMatmulFragment::validate_values`; `crates/domain/src/transformer/bounded_ops.rs` | Finite input/weight magnitude <=4, original BML real-domain checks, finite accumulator strictly <256 before each MAC. No symmetric lower bound is invented. Errors return no partial measurement and invalidate the engine. |
| Full logical work | `fragment_bounded_scheduler.rs`: `profile_with_template`, `Engine::run_inner` | `budget_steps * repeats <=100,000,000`, checked arithmetic; repeats 1..2048. Full and partitioned workers use the same complete logical budget. |

For the original emitted graph, `S(r,c)=2+r*(10+1908*c)`. The compact form is
`S'(r,c)=2+r*(10+1001*c)`. The conservative complete projection budget is
`r*(12+1001*c)`. A single 768-column row changes from 1,465,356 steps (rejected)
to 768,780 (admitted). These counts are validated with synthetic shapes; no
trained GGUF is needed or claimed.

For the documented Stories15M dimensions (six layers, width 288, FFN 768,
32,000 vocabulary), the resulting requirements are:

| Projection shape | Count | F64 payload per matrix | Compact graph rows | Full logical budget | Result |
|---|---:|---:|---:|---:|---|
| Q/K/V/O 288x288 | 24 | 663,552 bytes | 3 | 83,030,400 | Shape/work budget admits one repeat; trained values untested. |
| Gate/up 768x288 | 12 | 1,769,472 bytes | 3 | 221,414,400 | Rejected: full projection exceeds 100M. |
| Down 288x768 | 6 | 1,769,472 bytes | 1 | 221,408,640 | Rejected: full projection exceeds 100M. |
| Head 32000x288 | 1 | 73,728,000 bytes | 3 | 9,225,600,000 | Rejected: full projection exceeds 100M. |

After source/model/prompt admission, the first scheduled projection rejection in
model order is expected at `blk.0.ffn_gate.weight`, with
`full logical projection budget 221414400 exceeds unchanged 100000000 steps`.
That is a shape-derived expectation, not a report that this executor inspected
the trained file. The ordinary shape contract reproduces these exact budgets and
the original graph/matrix failures without allocating a complete Stories model.

All 43 projections contain 15,187,968 values: 121,503,744 F64 payload bytes in
the coordinator and 60,751,872 per split worker. Their transport needs 1,558
blocks for the full role or 794 per half. Those counts fit the *structural*
loading quotas; real metadata, weights, domains and frame bytes still require
validation. Coordinator F32 model/snapshot, expanded F64 matrices, selected u64
block plan, worker-owned weights, frames and metadata coexist. This is bounded
preload, not constant-memory streaming or an RSS guarantee.

Preparation profiles at most 32 candidate row shapes per matrix. Structural CSE
uses bounded O(N) node storage/hash lookup, with N<=4096. Execution and original
numerical validation still cost O(rows*columns*template work); scheduling reduces
duplicate operations and per-kernel allocation, not that scaling law. Metadata
for slices is O(blocks + rows); kernels are cached by bounded shape, and the
reusable three-slot buffer is O(max scheduled slice values). Stored weights are
still O(owned rows*columns).

## Reproduce locally without a model

Use the pinned toolchain and a separate target/output. Determine permitted CPUs
with `taskset -pc $$`; replace 0/1 below if needed. Do not run all ignored tests.

```sh
cargo test -p bml-worker --test fragment_scheduler_contracts --locked -- --nocapture
export BML_PROBE_CPU0=0 BML_PROBE_CPU1=1
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-scheduled-control
mkdir "$BML_PROBE_OUTPUT_DIR"
cargo test -p bml-worker --test fragment_generation_diagnostic --locked \
  synthetic_stories_widths_scheduled_workers_match_original_bml -- \
  --ignored --exact --nocapture --test-threads=1
./scripts/check.sh origin/master
```

Ordinary tests compare against an independently built original BML DAG, including
signed inputs, signed zero, cancellation, near-boundary values, invalidation and
full projection/repetition quotas. The 35x288 control crosses transport-block
boundaries. The ignored control executes dense 6x288 and 3x768 submatrices with
one full worker and two separate workers owning disjoint rows, and compares all
returned bits with the original BML recurrence. It is not a whole projection,
token-generation benchmark or a trained-model result. Clock readings describe
only the selected diagnostic; staging/copy/check times overlap the enclosing
wall/CPU interval and must not be summed with it or used as a tokens/s claim.

## Authorized Windows/WSL follow-up

The consolidated patch applies to clean base
`54d77b4b817dda76a59b92a3e618e4e9cf05f45d`. Verify the delivered patch SHA-256,
then `git apply --check /absolute/path/patch` before `git apply`. Preserve the
existing checkouts and use a new output directory per entry point. No model is
included or transferred by the patch.

The already authorized Stories15M F32 file must be exactly 98,357,920 bytes with
SHA-256 `61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`.
Use the fixed request format in `FRAGMENT_BLOCK_INITIALIZATION.md`; verify local
size/hash and that both explicit prompts fit context 8. Set the config before
either entry point: an absent `BML_PROBE_CONFIG` deliberately selects the synthetic
fixture, not Stories15M. Run authenticated loading first, then the preflight in
another new output directory:

```sh
export BML_PROBE_CONFIG=/absolute/path/request.json
export BML_PROBE_CPU0=0 BML_PROBE_CPU1=1
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-stories-initialization
mkdir "$BML_PROBE_OUTPUT_DIR"
cargo test -p bml-worker --test fragment_generation_diagnostic --locked \
  selected_external_gguf_block_initialization -- \
  --ignored --exact --nocapture --test-threads=1

export BML_PROBE_OUTPUT_DIR=/absolute/path/new-stories-scheduled-preflight
mkdir "$BML_PROBE_OUTPUT_DIR"
cargo test -p bml-worker --test fragment_generation_diagnostic --locked \
  selected_external_gguf_scheduled_preflight -- \
  --ignored --exact --nocapture --test-threads=1
```

This command records source admission and every shape profile without starting
workers or inference. With the documented shapes it is **expected to fail** at
FFN; preserve `scheduled-preflight.json`, stderr and nonzero status. Do not turn
that failure into success. The recipe is ready for loading/admission diagnosis;
**complete trained Stories15M inference is not ready under these limits**.
Another scheduler/compiler increment must reduce the actual complete FFN/head
work without relaxing the quota or changing the BML recurrence. Its numerical
and resource evidence must precede a complete generation run. No PMU, multihost
claim, model download, campaign or cloud execution is part of this proposal.
