# Native F32 projection backends: reference and opt-in AVX (v3)

This local v3 increment of `native-f32-isa-backends` is based on
`e84e07eac3f39d7a941829687f99247c0a4bfda0` and extends the v2 reference and
observability work. Tasks 1.1/1.2 identify the consumers and pin the scalar
oracles. Task 2.1 now has a genuine, opt-in AVX implementation for F32 head/FFN
projections. Automatic selection remains scalar. AVX2 and FMA backends are not
implemented; symbolic budgets and tensor storage are unchanged. There is no
performance claim or new real-model measurement.

## Which command executes which projection

| Consumer | Entry and head/FFN implementation | Numerical contract |
| --- | --- | --- |
| `cargo run -p bml-inference --bin bml-model -- run ...` | `inference/src/bin/bml-model.rs` → `driver::main_cli`/`execute` → `Session::prefill`/`decode` → `Model::project` | Scalar by default; opt-in AVX for F32 head/FFN. F32 operands widened before multiplication, ordered F64 accumulation, final F32 cast |
| ELF from `bml-model compile` | Generated `evaluate` → `driver::embedded_main` → `Session::begin_token`/`TokenStep::layer`/`finish` → the same `Model::project` | Same F32 reference and shared driver |
| `bml-cli run` on GGUF | `cli/src/main.rs::run_from_gguf` → `InferenceCompiler::forward_cached` → `matmul_f64`/`project_rows` | F64 activations, F32 weights widened to F64, explicit left fold from **+0.0**, F64 output |
| `bml-cli run --bml` or causal/symbolic directory | Projection callbacks to RPN or bounded symbolic programs | Separate contracts; no F32 ISA selection added |

In `crates/inference/src/model.rs`, `Session::forward_layer` calls `project` for
`ffn_gate`, `ffn_up` and `ffn_down`; `Model::final_logits` calls it for the head
(including tied token embeddings). Both direct F32 rows and decoded quantized
rows use F32 operands widened to F64 and a final cast to F32. The pinned
Rust 1.98.1 `sum::<f64>()` reference starts from **-0.0**. The original scalar
loops remain unchanged. The new AVX branch preserves that per-row contract.
A test-only module calls the real private projection with fully validated
models; the projection itself is not exposed as a new inference API.

The generated ELF uses ordered native layer calls and embeds authenticated model
resources, not a symbolic BMLX graph. It fixes `target-cpu=x86-64` at compilation.
That flag and CPU capability do not prove executed instructions. The use of
`Model::from_gguf` to validate an `InferenceCompiler` input does not make the
subsequent legacy F64 execution use this F32 model.

The preserved `fragment_native_projection.rs` prototype is explicitly
`native-f64-left-fold-v1`: it reproduces the legacy F64 callback and is not the F32
oracle. The default API of `crates/kernels/src/lib.rs` compares integer limbs,
while `tensor-simd` provides elementary F64 operations. Neither establishes F32
head/FFN inference; the new `native-f32` feature is a distinct API.

## AVX implementation and safety boundary

The `native-f32` feature in `bml-kernels` exposes a safe projection API accepting
little-endian weight bytes, F32 inputs and a mutable output slice. It rejects
empty dimensions, checked-size overflow, incorrect exact byte lengths and an
unavailable forced backend before writing any output. Runtime AVX detection
includes CPU and operating-system vector-state support. Only then can execution
enter the private `#[target_feature(enable = "avx")]` helper. The inference
crate retains its `deny(unsafe_code)` boundary.

Four AVX lanes represent four independent rows. Each row visits every column in
ascending order, with both F32 operands widened to F64 before separate
multiplication and addition. Accumulators start at `-0.0`; there is no horizontal
reduction or reassociation between columns. The final result is cast to F32.
The last one to three rows use the scalar reference; column counts need not be
multiples of four. Byte decoding and the local store require no F32 or SIMD
alignment.

The kernel performs no heap allocation, packing or bulk weight copy. This is not an
allocation-free inference claim: `Model::project` still allocates its output,
and dispatch, eligibility checks and checked atomic work counters add overhead.
For R rows and C columns, work remains R*C products and R*C ordered
additions, including floor(R/4)*C packed multiply/add pairs and scalar tails.
The exact 4*R*C weight-byte size is checked for overflow. There is no prepared
weight state; the source helper has four temporary F64 sums, independent of R
and C. This does not bound compiler stack spills. Stack usage, allocator
behavior, RSS and performance have not been measured by this increment. The kernel is a native IEEE API and can write non-finite results;
`Model` retains its finite-output check after the final F32 cast and discards a
failed local output. Structural/backend errors preserve caller output bits.

`Model::set_projection_backend` requires a mutable model before a session is
borrowed. It neither clones weights nor changes their fingerprint. AVX is used
only for F32 head, FFN gate, up and down tensors. Attention projections and
quantized head/FFN tensors retain the original scalar implementation.

## Opt-in report through the actual entrypoint

```sh
cargo run -p bml-inference --bin bml-model --locked -- \
  run --model /existing/model.gguf --tokens 1,3,69 --context 8 --predict 2 \
  --logits --projection-backend avx

# A native executable rebuilt with this driver accepts the same optional flag:
/existing/newly-built-model --tokens 1,3,69 --context 8 --predict 2 \
  --logits --projection-backend avx
```

These are invocation examples, not instructions to acquire another model.
Use valid token IDs for the model actually supplied. An older ELF does not gain
the new argument without being rebuilt; no existing artifact is modified.

With the flag, the successful JSON includes `projection_backend`:

- `requested`: `auto`, `scalar` or `avx` as provided.
- `selected`: the effective model configuration, `scalar` or `avx`.
- `implemented`: `["scalar", "avx"]` on x86/x86-64, otherwise `["scalar"]`.
  This is compiled implementation availability, distinct from CPU/OS support.
- `cpu_os_avx` / `cpu_os_avx2`: runtime feature detection including OS vector-state
  support on x86; false on other architectures. These are capabilities, not
  evidence that projections executed those instructions.
- `arithmetic`: `f32-inputs-f64-ordered-sum-f32-output`.
- `instruction_evidence`: `not-inspected`. The runtime report does not attest
  arbitrary build instructions; the captured disassembly below is separate.
- `scope`: F32 head/FFN; attention and non-F32 projections remain scalar.
- `work.avx_vector_groups`: completed groups of four rows in the AVX helper.
- `work.scalar_tail_rows`: remaining rows completed by that helper's scalar tail.
- `work.non_f32_fallback_calls`: attempted head/FFN calls retained on the scalar
  path because the stored weights were not F32.

Counters accumulate since model construction, including AVX work whose output
is subsequently rejected as non-finite. They are checked against overflow and
shared by concurrent sessions; reads are not a transactional snapshot. The CLI
creates one model per invocation. Counters do not alter numerical identity.

`auto` keeps the scalar path on every CPU. Forced `avx` fails before session
allocation/evaluation when CPU/OS support is absent; forced `avx2` fails as not
implemented. Unknown, missing and repeated choices also fail. A model whose
head/FFN tensors are all quantized can select the AVX configuration while
reporting zero vector groups and nonzero scalar fallbacks; this is explicit
coverage reporting, not evidence that those tensors ran AVX. `inspect`, `export`,
`compile` and legacy `bml-cli` do not acquire a new selector. Without the flag,
the previous JSON schema and scalar calculation remain unchanged.

## Verification and remaining acceptance criteria

Ordinary tests compare the scalar reference and AVX on the available AVX host,
including the independent bit oracles below. Kernel tests cover dimensions one
through nine, byte offsets zero through three, all row tails, output sentinels,
shape/overflow failures and native IEEE non-finite results. Capability-negative
selection tests are pure controls; they cannot establish execution on a machine
without AVX.

| Control | Observed scope and expected work |
| --- | --- |
| Validated session with nonzero attention/FFN weights, E=6, FFN=5, vocabulary 259 | One prefill token plus one decode: complete logits and internal K/V buffers match by F32 bits; 134 AVX groups and 14 scalar tail rows; attention remains scalar |
| CLI F32 GGUF and exported resources | Default/auto/scalar/available AVX preserve complete logits by F32 bits, IDs, context and KV byte budget; three prompt tokens plus two generated tokens yield 445 AVX groups and no tails |
| CLI independent head goldens | Two prompt tokens plus one decode: hardcoded bit oracles and selected ID; 267 AVX groups |
| CLI quantized fallback | One prefill token plus one decode: zero AVX groups, zero tail rows and eight non-F32 fallback calls; output matches the scalar reference |
| Embedded entrypoint | F32 resources appended to a test ELF; matching logit bits, unchanged native call counts, positive AVX work when selected, and rejection of AVX2 before native evaluation |
| Fresh native ELF from the real compile command | Synthetic F32 GGUF compiled by `bml-model compile`; eight CLI/ELF runs across default/auto/scalar/AVX preserve all 780 logits per run by their F32 bits, IDs/output and KV byte budget; AVX reports 445 groups; two AVX2 requests reject |

The embedded unit control uses the existing test-ELF helper. A separate completed
control also exercised the real compile command and its fresh native executable,
as recorded below. Both use synthetic fixtures; no new Stories15M run or other
real-model measurement is claimed. The internal KV comparison belongs to the
nonzero session control. CLI/ELF checks compare KV allocation bytes, not hidden
cache contents.

In the same environment and scoped inference-plus-kernels test selection, the
v2 reference baseline passed **101 tests** and the v3 candidate passed **110**.
The corresponding Clippy checks reported zero diagnostics for both. These
counts have a different scope from the historical inference-only counts below.
Local receipts are retained under
`/workspace/bml-worker-replay-2026-11-26/target/native-f32-avx-2026-11-28/`, including
`v2-base-tests.log`, `candidate-tests.log`, `final-debug-tests.log`, their available
exit receipts, and `final-clippy-summary.json`. The initial `clippy-summary.json` records three
findings that were corrected before the final check. Scoped checks do not replace the full
workspace gate.

Tasks 2.3/2.4 retain their outstanding platform and broader verification criteria.
No physical CPU without AVX was exercised; QEMU was not available in PATH or the identified local paths,
and no installation was attempted. Task 2.2 must justify a concrete AVX2 operation
rather than relabel this AVX kernel. FMA, benchmarks and BMLX remain separate.
Nothing here completes symbolic 8.6, task 5.2 or the release campaign.

## Optimized verification

The optimized checks passed **42 tests**: nine `bml-inference` library controls,
seven `bml-kernels` library controls, 16 CLI tests and 10 embedded-entrypoint
tests. The two ignored embedded child helpers are invoked by their ordinary
parent tests. Receipts are `release-lib-tests.log` and
`release-entry-tests.log`. An intermediate build failed with ENOSPC; its log is
retained as `release-entry-tests-enospc.log`, not counted as a successful run.
After the scoped debug tests and Clippy had completed, only this session's owned
debug cache was recycled, recovering 163 MiB. The subsequent release entrypoint
run passed; `debug-cache-recycle.json` preserves the recycling record.

`kernel-avx-disassembly.txt` identifies the release kernel-test ELF and its
`bml_kernels::native_f32::project_avx_rows` helper. The captured helper contains
`vmulpd` and `vaddpd` over YMM registers at `0x2d8cd`/`0x2d8d1`, with separate
product/addition and subsequent F64-to-F32 conversions. The displayed body uses
AVX instructions, including `vinsertf128`/`vextractf128`; it contains no FMA or
AVX2-only instructions. The scalar-tail callee is outside that extract, as is the
initial constant's data. Source and bit tests independently pin the negative
seed.

The independently captured `cli-avx-disassembly.txt` also contains the helper
linked into release `bml-model`: `vmulpd`/`vaddpd` at `0x62f3b`/`0x62f3f`, plus
the inlined scalar tail's `vmulsd`/`vaddsd` at `0x630bd`/`0x630c1`. No FMA or
AVX2-only instructions appear in that helper. `cli-disassembly-manifest.json`
records its flags and the binary SHA-256:
`adfc59f5621e7311b6e606e29698109ee8f1415b29333ac886f9be4e0e14bb34`.

These static inspections apply to their identified binaries/helpers, not every
function in the executables, an instruction trace or a performance result. The
builds use the generic x86-64 baseline with AVX local to the helper;
`target_feature(avx)` alone would not disable globally enabled AVX2/FMA. The
fresh model-specific executable below has execution evidence; the cited CLI
disassembly is not a separate inspection of that new executable.

The real `bml-model compile` command produced a fresh native executable with
Rust 1.98.1, `--release --locked --offline` and `-Ctarget-cpu=x86-64`, without a
mock compiler. `aot-compile.json` retains toolchain, generated-source/lock hashes
and build flags. `check_fresh_elf.py` and `fresh-elf-comparison.json` retain eight
successful runs and two AVX2 rejections: CLI and fresh ELF each ran without a
selector, with `auto`, with `scalar` and with `avx`, using tokens `1,3,69`, context
8 and two predicted tokens. Each run yielded 780 bit-identical F32 logits and
matching IDs/output/KV byte budget after excluding timing and backend metadata.
Each AVX run reported 445 vector groups, zero tails and zero quantized fallbacks.

| Synthetic artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `synthetic-f32.gguf` | 65,568 | `daa347d28746eb8b321976219bd88de7c96dbd4adc393564234e2dc3188be965` |
| `synthetic-native-avx` | 716,672 | `442a04dbfb04ff2fecf47521eb9b23d277dd178b9d67191c1ce1ee860dd22ae5` |

This confirms the compile-to-native route on the current AVX-capable host with
the small synthetic source. It does not establish real-model throughput,
execution without AVX or the complete workspace gate.

## Scalar reference oracles (task 1.2)

`model/projection_tests.rs` is compiled only by `cargo test`. Seven tests call
`Model::project` itself through `Model::from_tensors` with embedding width 6,
FFN widths 3/5 and 259 vocabulary entries. These are valid Llama dimensions: `down` has
six rows and three/five columns; gate/up have five rows and six columns. The
final head has 259 rows. Tensor bytes start at a one-byte offset, requiring no
special F32 or SIMD alignment. Hardcoded expected F32 bits are independent of
the production reduction:

| Property | Exact example | Expected bits |
| --- | --- | --- |
| Negative seed | three products `-0.0` | `80000000` |
| Column order | `[2^54, -2^54, 1]` | `3f800000` (reverse order gives zero) |
| F64 accumulator | `[2^24, 1, -2^24]` | `3f800000` (F32 accumulation gives zero) |
| Widen before multiply | `(1+2^-23)(1-2^-23)-1 = -2^-46` | `a8800000` |
| Subnormal products | two products `2^-149 * 0.5` | `00000001` |
| Signed underflow | `-2^-149 * 0.5` followed by zeros | `80000000` |
| Final cast ties | `1+2^-24`; `1+3*2^-24` | `3f800000`; `3f800002` |
| Above the tie | `1+2^-24+2^-50` | `3f800001` |
| Double rounding | `1+2^-24+2^-53` | `3f800000` |
| Last column | `1+2^-23+2^-25+2^-26+2^-26` | `3f800002`; dropping the last term gives `3f800001` |

The double-rounding oracle intentionally differs from summing exact real numbers
then rounding once: the existing F64 addition first rounds a tie, then the F32
cast rounds another tie. Tests also cover both zero signs, mixed signs, normal
minimum, subnormal ties, the last gate/up/head rows, shape mismatch, non-finite
inputs/stored weights and finite inputs whose final F32 output overflows. They
preserve rejection rather than clipping or relaxing tolerances.

The CLI contract introduced in v2 uses an F32 GGUF with unit embeddings, zero
FFN/attention projections, epsilon 3 and learned final norm 2. Thus the head
receives exact unit inputs. It checks ten independent bit oracles, the remaining zero logits and
the selected token in both prefill and one decode. V3 additionally runs those
oracles with AVX when available. The small head fixture does not establish
performance or internal KV-content parity on its own.

As historical v2 evidence, four hand-written sensitivity checks were run only
against an isolated copy, with a 30-second outer limit per `cargo test` process
and only these seven unit tests selected. The original seven passed before and
after the checks. The copy
was restored to the identical SHA-256; no counterfactual arithmetic remains in
the candidate or the control copy:

| Deliberate change in the F32 branch | Tests failing as expected |
| --- | ---: |
| Seed changed to positive zero | 1 |
| Reverse column traversal | 1 |
| Accumulate in F32 | 5 |
| Multiply in F32 before promotion | 2 |

These are bounded oracle-sensitivity checks, not a mutation campaign or coverage
claim. FMA is not used as an artificial negative control: two finite F32 operands
have an exact F64 product (at most 48 significand bits, exponent range inside
F64). Fusing that product with an F64 addition in the same order therefore does
not provide the usual intermediate-product-rounding counterexample. This fact
does not authorize an FMA backend, reassociation, a new precision, or an ISA claim.
The v3 helper inspection is recorded above; the distinct FMA experiment remains
pending.

The historical v2 reference checks used pinned Rust 1.98.1 and cached dependencies:

```sh
cargo test -p bml-inference --locked
cargo test -p bml-inference --release --lib --locked scalar_projection
cargo test -p bml-inference --release --locked --test cli_contracts \
  native_projection_cli_preserves_signed_zero_cancellation_and_cast_oracles
```

The historical v2 inference-only package suite passed 96 tests (85 on clean
e84e07e; 88 in the prior local observability candidate). Two ignored child-helper
tests are intentionally invoked by the ordinary embedded tests; they are not
skipped real-model tests.
The seven scalar oracles and the new CLI oracle also passed in that v2 optimized
release profile. These are preserved historical results, not the v3 release
entrypoint result or the complete workspace gate.

## Minimum preparation for the full gate

The executor's scratch space is insufficient for the full base/candidate gate.
During v3 preparation, 233 MiB remained after recycling a verified, owned release
cache; `cache-recycled.json` and `debug-cache-recycle.json` retain the associated
records. This is a point-in-time observation, not a reservation of free space.
BMLX diagnostics and evidence are preserved. No full gate result is claimed.

Use adequate authorized local storage for two fresh worktrees and targets (allow
at least 4 GiB additional scratch as a planning floor, not a guaranteed maximum),
the pinned toolchain and already cached dependencies. Keep all compiler flags,
environment and resource limits identical. Apply the consolidated v3 patch only
to the candidate worktree based on e84e07e. In each respective worktree, with a
distinct empty `CARGO_TARGET_DIR`, run the unmodified canonical entrypoint:

```sh
export CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
# Set CARGO_TARGET_DIR to the corresponding fresh base or candidate target.
./scripts/check.sh e84e07eac3f39d7a941829687f99247c0a4bfda0
```

Retain each complete log and exit status; compare failures on the identical
configuration. The gate includes formatting, Python tools, workspace Rust tests,
the historical audit, traceability and the Clippy ratchet. Do not turn a partial
package run into a pass for task 5.2. No workflow or campaign dispatch is required.

## Optional packed output head

For an F32 output head, pass `--projection-backend avx --head-pack-bytes N` to
`bml-model run`. The byte limit covers the additional packed weight buffer.
The original weights, allocator metadata, session and KV storage are separate.
The head requires `rows * columns * 4` bytes. A successful explicit request
reports the selected layout, budget, allocated payload bytes and preparation
time in `head_layout`. The copy is reused throughout prefill and decode.
Insufficient budget, size overflow, unavailable AVX, a non-F32 head, or a failed
allocation ends the explicit request with an error. Omitting the option keeps
the existing row-major projection path and the existing backend policy.

## Integration scope

This opt-in implementation advances OpenSpec `native-f32-isa-backends`.
The default scalar path, native fragment routing, and remote FFN execution
remain separate. The packed head applies to the explicitly configured
monolithic model path; it does not change the standalone fragment workers.
This does not establish AVX2 or close the platform, real-model or FMA matrix.

### Historical Windows crossover

On the previous candidate (tree `aa1fa6a64fde5a30be71075c4ff7374f8fd4c420`),
a Ryzen 7 PRO 5750G running Windows used one logical CPU, identical 98,357,920-byte
Stories15M F32 weights, context 32, and six alternating pairs per prompt and
output length. Explicit AVX was used in both arms. The 72 fresh-process samples
did not flush the OS file cache. Output IDs and all recorded logit bits agreed
with the scalar control before timing.

| Prompt | New tokens | Row-major median, ms | Packed median, ms |
| --- | ---: | ---: | ---: |
| Hello | 1 | 107.824 | 111.465 |
| Hello | 4 | 137.864 | 130.751 |
| Hello | 16 | 263.952 | 210.008 |
| Hi | 1 | 108.410 | 111.395 |
| Hi | 4 | 138.407 | 131.309 |
| Hi | 16 | 260.949 | 208.832 |

Wall time includes launch, load, inference, output and exit. Packing used
36,864,000 additional weight bytes and took 13.06–14.00 ms (medians). These
measurements do not cover 2–3 tokens, the integrated tree, AVX2, Linux or a
distributed ELF. They are preserved as prior evidence, not a retest.

### Integrated Linux x86-64 disassembly audit and CI contracts (`d9bed1c`)

On integrated `master` commit `d9bed1c82095e09a969e0d729faf7c67171821b4`, GitHub Actions `Native kernel campaign` (run `46416940517`, runner `ubuntu-24.04` `x86_64`) ran `tools/audit_f32_isa_binary.py` against the unstripped release `bml-model` binary (`3,136,000` bytes, SHA-256 `bbe2608f3f9a1df4e64a042e59c91d6c4acd8872f54807fdfef5d54897221543`, `rustc 1.98.1`, `-Ctarget-cpu=x86-64 -Ctarget-feature=-fma`) and archived the receipt at `quality/evidence/native-f32-isa-audit-x86_64.json`:

- Classification: `avx-only` (`avx2_required: false`, `fma_detected: false`).
- `bml_kernels::native_f32::project_avx_rows`: 247 instructions, `vmulpd` and `vaddpd` present, zero FMA instructions, zero AVX2-only instructions.
- `<bml_kernels::native_f32::PackedHead>::vector`: 127 instructions, `vmulpd`, `vaddpd`, `vcvtps2pd`, and `vcvtpd2ps` present, zero FMA instructions, zero AVX2-only instructions.

GitHub Actions `Rust quality` (run `46416940309`, runner `ubuntu-24.04` `x86_64`) passed `Contracts and static analysis`, `Coverage baseline`, and `Mutation of changed code`, covering CLI (`@C118` in `cli_contracts.rs`), embedded ELF (`embedded_contracts.rs`), session (`projection_tests.rs`), and kernel (`native_f32.rs`) contracts including `--head-pack-bytes` and bit-for-bit scalar/AVX/packed parity. Note on FMA negative controls: because two 24-bit F32 significands multiply into at most 48 bits, `f64::from(w) * f64::from(x)` is exact in IEEE binary64 (53-bit significand); FMA prohibition is enforced statically by `tools/audit_f32_isa_binary.py` and its unit negative controls without fabricating counterexamples outside the contract.

Unexecuted platforms explicitly declared: a physical `x86_64` CPU without AVX (capability-negative selection is exercised by pure unit tests and real `aarch64` runs on `ubuntu-24.04-arm` and `aarch64-apple-darwin`, not on a physical non-AVX x86-64 host).

## Separate packing/allocation/RSS and opt-in FMA experiments (`3.1` and `3.4`)

To measure prepared-weight costs without hiding preparation inside kernel execution (`3.1`) and to evaluate FMA under a separate opt-in numerical contract (`3.4`), `bml-kernels` adds:

- Read-only `PackedHead::rows()` and `PackedHead::cols()` accessors on the existing `native-f32` layout.
- A separate opt-in Cargo feature `native-f32-fma-experimental = ["native-f32"]` exposing `bml_kernels::native_f32_fma_experimental`, which `bml-inference` does **not** enable. `bml-model` and `native_f32::Backend::Avx` (`project_avx_rows`, `PackedHead::vector`) remain AVX-only with zero FMA instructions (`tools/audit_f32_isa_binary.py`).
- Declared FMA numerical policy `NUMERICAL_POLICY = "experimental-f32-widened-to-f64-ordered-fma-f32-output"`: both F32 operands are widened to F64 (24-bit significands yield an exact <= 48-bit product inside F64's 53-bit significand and normal exponent range), columns are visited in ascending order from `-0.0f64`, and `_mm256_fmadd_pd` / `f64::mul_add` accumulate before the final F32 cast.
- Explicit comparison (`compare_against_exact`) and a genuine 32-bit FMA divergence control (`f32_fma_divergence_control`: `(1 + 2^-23)*(1 - 2^-23) - 1`, separate F32 `0x0000_0000` vs fused `0xa880_0000`, `abs_diff_f64 = 2^-46`), verifying that distinct bits are flagged rather than silently labeled bit-exact (`@C120` in `tests/integration/native_f32_contracts.rs`).
- Reproducible runner `tools/measure_native_f32_experiments.py` + `crates/kernels/examples/native_f32_experiment.rs` wired into `.github/workflows/native-kernels.yml` on both `ubuntu-24.04` (`x86_64`) and `ubuntu-24.04-arm` (`aarch64`):
  - Instruments allocations via `MeasuredAllocator` (with a 4096-byte positive control), separates preparation (`PackedHead::new`, 1 allocation equal to `payload_bytes`, `copied_weight_bytes == payload_bytes`), reuse (`0` allocations), invalidation (`drop` reclaims all live packed bytes), and clean failures (`budget = required - 1` and overflow allocate only the small error `String`, never the weight buffer).
  - Captures Linux `/proc/self/status` `VmRSS` / `VmHWM` vs `payload_bytes` plus `RUSAGE_CHILDREN` `ru_maxrss` without conflating requested heap bytes with OS RSS.
  - Alternates backend execution order across 7 repetitions over `small_259x64` (`66,304 B`), `medium_4096x288` (`4,718,592 B`), and `stories15m_head_32000x288` (`36,864,000 B`), reporting total vs prepared cost for `k in [1, 2, 4, 8, 16, 32, 64]` and preserving no-net-benefit cases explicitly (`break_even_evals: null` or `k1_no_net_benefit: true`).
  - On Linux `x86_64`, statically disassembles the unstripped release `native_f32_experiment` binary to prove both that exact `project_avx_rows` / `PackedHead::vector` still have zero FMA / zero AVX2-only instructions and that experimental `project_avx_fma_rows` / `vector_packed_avx_fma` emit genuine packed `vfmadd*pd` instructions.

### Measured Linux x86-64 and aarch64 receipts (`c81c6b3`, run `46429216198`)

Archived receipts:
- `quality/evidence/native-f32-packing-and-fma-x86_64.json` (`ubuntu-24.04` `x86_64`, pinned `taskset` CPU 0, `rustc 1.98.1`, GitHub Actions `Native kernel campaign` run `46429216198`)
- `quality/evidence/native-f32-packing-and-fma-aarch64.json` (`ubuntu-24.04-arm` `aarch64`, capability-negative AVX/FMA verification + packing allocation/RSS measurements)
- Companion quality gate: `Rust quality` run `46429216344` (`Contracts and static analysis` ✓ including `@C120`, `Coverage baseline` ✓ `88.75%` lines / `80.48%` functions, `Mutation of changed code` ✓ **57/57 caught mutants, 0 missed, 0 timeouts**, 4 unviable).

**Static ELF disassembly of `native_f32_experiment` (`x86_64`)**:
- Exact AVX helpers remain isolated (`exact_avx_isolated: true`, `exact_avx_fma_detected: false`, `exact_avx_avx2_required: false`): `project_avx_rows` and `<PackedHead>::vector` emit `vmulpd`/`vaddpd` with zero FMA and zero AVX2-only instructions.
- Experimental FMA helpers emit genuine hardware FMA (`experimental_fma_detected: true`, `experimental_fma_avx2_required: false`): `project_avx_fma_rows` and `vector_packed_avx_fma` emit packed `vfmadd213pd` and scalar tail `vfmadd213sd`/`vfmadd231sd` with zero AVX2-only instructions.

**Lifecycle & allocation contracts (`3.1`, `x86_64`)**:
- `budget_short_by_one` (`66,304 B` payload): rejected cleanly; only the `90 B` error `String` is allocated and freed (`net_live_delta_bytes = 0`), never the weight buffer.
- `shape_overflow`: rejected cleanly; only the `25 B` error `String` is allocated and freed (`net_live_delta_bytes = 0`).
- `pack_reuse_invalidation`: 1 allocation of `66,304 B` (`reserved == payload == copied`), 4 reuse calls with `0` allocations and identical output checksums, `drop` restores `live_delta_after_drop_bytes = 0`.

**Packing preparation, RSS vs payload, and crossover (`3.1`, `x86_64`, 7 alternating reps)**:

| Workload | Payload | Prep median | `VmRSS` live delta / Peak `VmHWM` | `avx_row_major` | `avx_packed` | Total at `k=1` (no net benefit) | Break-even `k` | Total at `k=16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small_259x64` | 66,304 B | 11.24 µs | 0 B / 2.37 MiB (`37.4×`) | 7.89 µs | 3.17 µs (`2.49×`) | `0.55×` (7.89 vs 14.40 µs) | 3 evals | `2.04×` |
| `medium_4096x288` | 4,718,592 B | 677.5 µs | 0 B / 11.38 MiB (`2.53×`) | 545.8 µs | 237.1 µs (`2.30×`) | `0.60×` (545.8 vs 914.6 µs) | 3 evals | `1.95×` |
| `stories15m_head_32000x288` | 36,864,000 B | 20.57 ms | +36,868,096 B / 77.13 MiB (`2.19×`) | 7.25 ms | 1.90 ms (`3.82×`) | `0.32×` (7.25 vs 22.47 ms) | 4 evals | `2.28×` |

All kernel executions recorded `0` heap allocations and `0` requested bytes per call. At `k = 1` and `k = 2` evaluations, packing has **no net benefit** on any shape (`0.32×`–`0.95×`), preserving the `Packing sin beneficio neto` requirement explicitly. Peak `VmHWM` (`77.13 MiB` on `35.16 MiB` payload) reflects coexistence of the original row-major weights, the packed copy, and process overhead (`2.19×` payload), never conflated with requested heap bytes.

**Separate opt-in FMA experiment (`3.4`, `x86_64`, policy `experimental-f32-widened-to-f64-ordered-fma-f32-output`)**:
- Numerical parity: `36,355 / 36,355` outputs matched exact scalar bits identically across row-major and packed shapes (`0` finite / `0` non-finite divergences), confirming the 48-bit exact-product binary64 invariant empirically.
- Divergence reporter control: `f32_fma_divergence_control` flagged `1` finite bit divergence (`0x0000_0000` vs `0xa880_0000`, `abs_diff_f64 = 2^-46 = 1.421e-14`), verifying that real FMA bit differences are never masked.
- Performance vs exact non-FMA AVX: row-major FMA was `0.97×` (`small`), `1.00×` (`medium`), and `0.99×` (`stories15m_head`); packed FMA was **slower** than exact AVX at `0.90×` (`small`), `0.78×` (`medium`: 305.5 vs 237.1 µs), and `0.78×` (`stories15m_head`: 2.425 vs 1.896 ms), because single-accumulator strictly ordered `vfmadd213pd` lengthens the loop-carried accumulator latency chain compared to `vmulpd` + `vaddpd`.
- **Decision**: Do **not** promote FMA into `bml-model` or `Backend::Avx`; the exact non-FMA AVX path is both more portable (AVX-only) and faster under the ordered F64 accumulation contract.
