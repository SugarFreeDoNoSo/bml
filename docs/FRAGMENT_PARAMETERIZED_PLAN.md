# Parameterized checked-BML diagnostic

This second local increment supports OpenSpec `fix-placeholders` 8.5.8 without
closing it or `bml-inference-pipeline` 8.6. It is based on `54d77b4` plus the
preserved block/scheduler diagnostic. No production API, stored artifact format,
worker protocol, workflow, graph limit or numerical tolerance changes.

## A different, explicit execution contract

`crates/worker/tests/support/fragment_parameterized_plan.rs` implements
`hybrid-checked-bml-parameterized-v1`. It is an opt-in test backend, not execution
of persisted RPN or proof of a complete BML transformer DAG. The generation
control retains native embeddings, normalization, RoPE, attention and SwiGLU in
the coordinator. Its projections still use the original bounded BML expression;
there is no native dot product, FMA, reassociation or algebraic simplification.

The backend builds one topological instruction plan. It reuses that plan across
bounded row lanes and ordered columns, rather than building an expression per
product or evaluating an original scalar DAG and then a second RPN program.
Each dynamic BML operation is checked once by `Basis::Bml.apply_real`, and the
value just checked becomes the execution result. This preserves the partial
real-domain contract; a finite final sum is not accepted as a substitute for
checking intermediates.

Only constant and input-only nodes are hoisted. Weight-only, mixed and
accumulator-dependent instructions stay in their original topological order.
Input caches are rebuilt for every request, including an input mutated at the
same address. Hoisted input errors are retained and surfaced when execution
reaches the corresponding canonical node after checking the accumulator. Failed
lanes stop; other lanes in that block continue only to identify the first failing
row/column in original row-major order. Results remain private until the whole
projection succeeds. Any failure invalidates the engine.

This backend has **another explicitly named budget**, measured in checked
scalar BML applications. It does not convert that unit into graph instructions
or satisfy the old graph gate by renaming its work. Every profile records both
`reference_graph_steps` / `reference_graph_admitted` and the separate plan cost
and admission result. This is the static RPN profile of the preceding
`exact-cse-adaptive-rows-v1` scheduler, not a new graph validation or execution.
FFN is admitted by the new diagnostic while that CSE graph profile remains
rejected at its unchanged limit. The older, non-CSE 32-row initializer is another
profile and already rejects a Q chunk; it is not the reference column below.

## Cost before execution

The 9,225,600,000 figure for a 32000x288 head is a conservative count of expanded
RPN instructions, including loop/index and stack/address operations. It is not
FLOPs, CPU instructions or elapsed time. Its one-row bound is
`rows * (12 + 1001 * columns)`. The actual ideal three-row schedule would have
9,225,557,334 steps; respecting the 32-row transport boundaries would add a little
overhead. None of these full-head RPN executions is performed here.

The original dot-step contains 250 BML nodes; structural sharing reduces them
to 191. The reusable plan classifies those 191 nodes by dependencies:

| Dependency | BML nodes | Frequency |
|---|---:|---|
| Configuration only | 31 | Once at engine preparation |
| Input only | 48 | Once per column and request |
| Weight only | 34 | Once per MAC; no derived-weight cache |
| Input and weight | 70 | Once per MAC |
| Accumulator only | 5 | Once per MAC |
| Accumulator, input and weight | 3 | Once per MAC |

A cold full projection therefore needs `31 + 48*c + 112*r*c` checked BML
applications. Each valid application performs `exp2`, `log2` and subtraction
plus domain/range checks; it has no fixed FLOP equivalence. Hoisting does not
remove the 70 mixed nodes merely because their inputs were previously prepared.
Even caching every weight-only result would leave 718,861,824 BML applications
for a new complete-head input. Counting only the 73,728,000 accumulator-dependent
applications would hide 645,120,000 mixed applications and is invalid accounting.

| Shape | MACs | Cold checked BML applications | CSE RPN reference bound | Plan / static CSE admission |
|---|---:|---:|---:|---|
| Q 288x288 | 82,944 | 9,303,583 | 83,030,400 | yes / yes |
| FFN gate/up 768x288 | 221,184 | 24,786,463 | 221,414,400 | yes / no |
| FFN down 288x768 | 221,184 | 24,809,503 | 221,408,640 | yes / no |
| Synthetic head prefix 1024x288 | 294,912 | 33,043,999 | 295,219,200 | yes / no |
| Complete head 32000x288 | 9,216,000 | 1,032,205,855 | 9,225,600,000 | no / no |

The three selected larger controls together execute **82,639,903** applications
including one shared 31-application preparation. They reserve **82,704,508** to
cover duplicated hoist/preparation if ownership were split across two engines.
They must execute every MAC,
even though the dense fixture deliberately repeats eight row patterns to keep
an independent original-BML oracle bounded. The 1024-row control is explicitly
a standalone synthetic submatrix; it is not admission or execution of one part
of the rejected 32000-row logical head.

## Budgets, ownership and memory

All existing source, identity, context, row ownership, coverage and transport
limits remain those of `FRAGMENT_BLOCK_INITIALIZATION.md`. The new backend
consumes a verified `Loaded` value, revalidates manifests/hashes and moves only
the owned blocks. It does not reconstruct a full F64 matrix. No new TCP command
or frame is introduced; transport support for this backend is not claimed.

| New diagnostic quantity | Bound |
|---|---:|
| Complete logical projection, including repeats and cold preparation | 100M checked BML applications |
| Cumulative engine lifetime, including preparation and failed work | 100M reserved checked BML applications |
| Caller-selected tighter lifetime budget | 1..100M; cannot raise the ceiling |
| Columns | 1..1024 |
| Row lanes per block | <=32 |
| Topological plan nodes | <=1024; actual template has 204 |
| Scratch payload | <=256 KiB; actual template needs 52,224 bytes |
| Input-cache payload | <=2 MiB; 768 columns need 1,253,376 bytes |
| Output payload per complete logical projection | <=256 KiB |
| Progress events | One per owned block, <=4096 |

Reservations use complete logical shapes before splitting worker ownership;
repetitions multiply dynamic work. Neither blocks, halves nor subsequent calls
reset the lifetime ledger. Actual checked calls, completed MACs and conservative
reservations are separate counters. Preparation and input hoist are charged.
The complete two-part reservation is `62 + 96*c + 112*r*c`, versus the actual
single-engine cold cost `31 + 48*c + 112*r*c`. This distinction matters near the
ceiling: 1162x768 costs 99,987,487 cold applications on one engine but 100,024,382
across two halves, so the profile rejects every role. The lifetime ledger is
per engine; this increment does not implement a shared cluster ledger.
Progress records row coverage, repeats and cumulative MAC/BML counts without
publishing partial numeric results. Constant, scratch, cache, output and owned
weight payloads are bounded before allocation. Metadata, errors, plan objects,
source/oracle copies and allocator overhead are additional; payload bounds are
not an RSS guarantee.

Work remains O(rows*columns*112) dynamic BML applications plus O(columns*48)
input preparation. The instruction plan and scratch are reused, while weights
remain O(owned rows*columns). This removes duplicate work and dispatch overhead;
it does not make the complete head or complete Stories15M generation fit the
declared work budget. CPU cache residency and throughput require separate evidence.

## Reproduction

Use the pinned toolchain, a separate target and fresh evidence directories.
Ordinary contracts require no model:

```sh
cargo test -p bml-worker --test fragment_plan_contracts --locked -- --nocapture
```

The bounded larger control executes complete synthetic FFN shapes and the
declared head prefix on one allowed CPU. Select that CPU after inspecting
`taskset -pc $$`. The optional Cargo setting optimizes only the worker package;
it is not a claim of an entirely optimized production build. A timeout remains
a failure, not a successful partial measurement:

```sh
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-plan-dimensions
mkdir "$BML_PROBE_OUTPUT_DIR"
timeout 120s taskset -c 2 cargo \
  --config 'profile.test.package.bml-worker.opt-level=2' \
  test -p bml-worker --test fragment_plan_diagnostic --locked \
  parameterized_dense_ffn_and_head_prefix_match_original_bml -- \
  --ignored --exact --nocapture --test-threads=1
```

Preserve `parameterized-real-dimensions.json`, output/status, source revision and
source-file hashes. It reports exact comparison of every output against eight
independent original BML row patterns, full counted multiplicity, block progress,
wall intervals and whole-process memory observations. This fixture does not
measure an arbitrary trained-weight distribution or full vocabulary logits.

The separate causal fixture control compares two prompts, generated IDs, logits
and confirmed KV bits against the existing BML projection backend:

```sh
export BML_PROBE_OUTPUT_DIR=/absolute/path/new-plan-generation
mkdir "$BML_PROBE_OUTPUT_DIR"
cargo test -p bml-worker --test fragment_generation_diagnostic --locked \
  synthetic_parameterized_generation_matches_original_bml -- \
  --ignored --exact --nocapture --test-threads=1
./scripts/check.sh origin/master
```

This last diagnostic always constructs its fixed synthetic fixture and does not
select an external GGUF. It runs locally without new worker processes. No Windows
operation, model acquisition, campaign, deployment or publication is involved.
The previous block/scheduler patch and its evidence remain preserved separately.

## Local measurements and limits of the evidence

The bounded dimension control on 2026-11-28 compared all 2,080 output rows bit
for bit with the original BML oracle. The actual counts were 737,280 MACs,
82,639,903 checked BML applications including preparation, and 65 complete
transport-sized blocks; the conservative reservation was 82,704,508. No repeated
row was skipped. The process reported a peak resident set of 14,768 KiB, which
includes source matrices, plan, oracle, reports and allocator overhead.

One run with the worker-package optimization setting above took 3.741 seconds
for the entire dimension control. Request wall intervals were 585.816 ms for
768x288, 599.390 ms for 288x768, and 795.612 ms for the 1024x288 prefix. They cover
input hoist, checked execution, copies and progress recording after admission;
they exclude engine preparation and initial input-declaration checks. These are
single-run diagnostics on synthetic repeated patterns, not a performance
comparison, trained-model latency or tokens/second estimate.

The fixed causal fixture also matched the original projection backend for both
prompts, two sampled IDs each, all 1,040 logits and all 176 confirmed KV values.
ABA sampled `[69,69]`; BAB sampled `[1,69]`. The sampled BOS in BAB is excluded
from the new-token count: these are three new tokens in total, not four. That test
uses native coordinator operations, no external model and no process workers.
The inherited session record contains timing fields; they do not establish a
trained-model throughput claim. Deferred input-hoist error ordering was reviewed
in the source; no valid in-bound operand activating that particular error branch
was identified, so dynamic coverage of that branch is not claimed.
