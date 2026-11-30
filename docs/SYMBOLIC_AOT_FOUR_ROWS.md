# Bounded symbolic AOT comparison: four Stories15M rows

This opt-in example is preparation for OpenSpec `bml-inference-pipeline` 8.6.
It compares four rows of one projection, not a complete symbolic forward.
No model, AOT, output vectors or benchmark results are included.

With the pinned Rust toolchain and a locally verified Stories15M F32 GGUF
(98,357,920 bytes, SHA-256
`61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`),
provide its existing bounded v4 symbolic AOT and the independently verified
manifest identity. Use a new private output directory; the example writes
activation and weight bytes for diagnosis, which should not be committed.

```sh
cargo build --release --locked -p bml-runtime --example symbolic_aot_real_rows_control
timeout 20s target/release/examples/symbolic_aot_real_rows_control \
  "$AOT_DIR" "$STORIES_GGUF" "$MANIFEST_SHA256" "$NEW_OUTPUT_DIR"
```

The example captures the first four rows of the initial Q projection and
aborts before any KV write. The input activation is from native embedding and
RMS normalization. It compares the authenticated RPN and the memoized symbolic
consumer on the same input with a 2,195,720 logical-step cap per arm and a
512 KiB auxiliary payload bound, not a whole-process RSS bound.
Only an exit status of zero with `four_rows_bitwise_equal` in the report
constitutes evidence for these rows. Timing is descriptive, not throughput.
Fixture tests do not establish real-model completion or close 8.6 or 8.6.7.

```sh
cargo test --locked -p bml-runtime --example symbolic_aot_real_rows_control
```
