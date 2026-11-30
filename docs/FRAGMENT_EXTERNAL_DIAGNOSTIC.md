# External F32 input admission for the fragment diagnostic

This local diagnostic is an incremental preparation for OpenSpec
`fix-placeholders` 8.5.8. It does not close that task, implement the production
worker protocol, or establish trained-model or full-symbolic parity.

The test harness uses `InferenceCompiler::forward_cached_with_projection` for
matrix projections. Embeddings, normalization, RoPE, attention and SwiGLU remain
on the coordinator. The original benchmark sources and evidence are preserved
outside this isolated checkout.

The separate optional blocked initializer is documented in
`FRAGMENT_BLOCK_INITIALIZATION.md`. Its weights-ready receipt does not admit
execution or change the legacy budgets below.

## Select a source

Create a request JSON with exactly these fields:

```json
{
  "model_path": "/absolute/path/to/an-authorized-model.gguf",
  "sha256": "61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a",
  "prompts": ["Hello", "Hi"],
  "context": 8,
  "generated_tokens": 2
}
```

The example hash identifies the authorized Stories15M F32 input. It is not an
assertion that this model passes the diagnostic's current budgets. No model is
acquired by this command. Use an existing, authorized local file only. Relative
paths resolve against the working directory, not the JSON's directory.

The loader reads at most 128 MiB, verifies the expected SHA-256 before parsing,
and uses a private read-only snapshot. Every tensor must be F32. Model metadata,
tokenizer and explicit prompt strings determine dimensions and input IDs; prompts
are not guessed from the model. Without `BML_PROBE_CONFIG`, the original small
synthetic control is selected with its fixed known digest.

Use a new output directory for each invocation. Keep the repository's pinned
Rust toolchain and Cargo lockfile:

```sh
export BML_PROBE_CONFIG=/absolute/path/to/request.json
export BML_PROBE_OUTPUT_DIR=/absolute/path/to/new-evidence
mkdir "$BML_PROBE_OUTPUT_DIR"
cargo test -p bml-worker --test fragment_generation_diagnostic --locked selected_external_gguf_preflight -- --ignored --exact --nocapture --test-threads=1
```

This exact test admits or rejects the source and graphs without starting workers
or evaluating inference. A rejection is a failing command, recorded as
`rejected_before_workers` in `admission.json`; never treat that as model validation.
An accepted preflight does not establish that future activations fit the numerical
domain. A preexisting evidence file is never overwritten.

After a successful preflight, a separate new directory and CPUs actually available
in the host can be used for one functional pass (not the repeated benchmark):

```sh
export BML_PROBE_CPU0=0 BML_PROBE_CPU1=1
export BML_PROBE_OUTPUT_DIR=/absolute/path/to/new-functional-evidence
mkdir "$BML_PROBE_OUTPUT_DIR"
taskset -c 2 cargo test -p bml-worker --test fragment_generation_diagnostic --locked selected_external_gguf_matches_preloaded_local_and_workers -- --ignored --exact --nocapture --test-threads=1
```

Linux 64-bit is required; Windows needs its existing Linux/WSL environment. The
shown CPU numbers are examples and must first be checked against available affinity.
Local, single-worker and two-worker projections must match every logit and confirmed
KV bit. Native comparisons remain descriptive unless an applicable tolerance was
fixed in advance. A native greedy divergence currently fails before the final
numeric report; admission and stderr remain available. EOS stops generation; BOS,
EOS and prompt positions do not enter the new-token count. Raw sampled IDs remain
recorded, and their computation time remains in the denominator.

## Unchanged execution and transport budgets

- At most 128 projection matrices, 100,000 values per matrix.
- Whole initialization frame at most 2 MiB; each frame still checked on both sides.
- Chunks at most 32 rows; opcode bytes at most 32 KiB; default GraphLimits.
- At most 100M evaluator steps per sample; input/weight magnitude bounds remain 4.
- Context at most 8, at most two sampled IDs, KV payload at most 1 MiB per session.

The full initialization JSON is counted by a bounded writer before worker launch.
This check occurs after model preload/F64 expansion; it is not a claim of streaming
or zero allocation. Source, matrix and count limits bound that preparatory work.
Actual input-domain validation is still required for every projection execution.

A larger model needs a separately reviewed bounded tensor/chunk initialization
protocol or authenticated local weight preload. That increment must retain source
identity, complete nonoverlapping row coverage, per-frame and aggregate resource
budgets, and preflight failures. Simply raising the current constants is not an
implementation of streaming. No such transport increment is included here.

## Verification

`cargo test -p bml-worker --locked` includes admission, invalid-input and EOS tests.
The opt-in functional test above exercises real parser/compiler/evaluator code on
a selected small GGUF. A synthetic input remains synthetic evidence even when
passed via the external-source interface. No campaign, real model performance,
multihost result or PMU claim follows from these tests.
