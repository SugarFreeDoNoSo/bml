## 1. Adapter
- [x] 1.1 Pin the GGUF and CPU backend revisions.
- [x] 1.2 Build the worker, coordinator and optional routed expert operator.
- [x] 1.3 Check the transport and evidence parser.

## 2. Ohio
- [x] 2.1 Verify all weights and save local reference logits.
- [x] 2.2 Load 16 workers and check nine produced positions.
- [x] 2.3 Time decode and verify teardown.

## 3. One worker per vCPU
- [x] 3.1 Enforce single-threaded computation and record worker inventory.
- [x] 3.2 Time three warmed 64-step runs on four 1-vCPU Fargate tasks.
- [x] 3.3 Compare output IDs and cost with the 16-worker run, then verify teardown.

## 4. Coordinator and fragment study
- [x] 4.1 Validate strided activations and route multiple batch rows.
- [x] 4.2 Benchmark repeated activation references and prefill chunks against a 64-step control.
- [x] 4.3 Run 1, 2 and 4 sequences in a shared batch and compare continuations.
- [x] 4.4 Compare lossless One/Magma root IDs, rANS and zlib on sampled GGUF frames.
- [x] 4.5 Isolate the numerical divergence of greedy text between batch sizes with fixed token histories and logits.
  - [Forced-history regression at layers 0 and 16](../optimize-qwen4-bmlx/evidence/parity-ohio.json) and [executable assertions](../../../tools/test_qwen4_optimization.py). The [controlled kernel and capacity experiments](../optimize-qwen4-bmlx/evidence/implementation.md) isolate the two factors for the reported prompts. With four reserved slots and the GGML fallback, all nine forced positions agree across batch sizes 1, 2 and 4 in both the original backend and the integral DAG. This closes the diagnosis only. Default execution and slot permutations still fail the exact promotion gate.

## 5. Grouped requests and long generation
- [x] 5.1 Validate the combined dispatch and scatter with strided two-row inputs.
- [x] 5.2 Run separate 1,024 and 2,048 step cohorts on four one-thread workers.
- [x] 5.3 Validate the common prefixes, completion lengths, per-window timings and expert counts.
- [x] 5.4 Compare the EML residual archive with entropy and arithmetic controls, including full restoration.

## 6. Weight transport and shared-memory execution
- [x] 6.1 Validate 24 KiB, 256 KiB and 1 MiB records. Preserve 24 KiB activation and sample limits.
- [x] 6.2 Separate grouped dispatch planning from evaluation and prioritize the busiest owners.
- [x] 6.3 Execute routed experts directly on the GGML threads and validate per-thread coverage.
- [x] 6.4 Compare complete FP32 logit streams on one host with loopback TCP and shared memory.
- [x] 6.5 Stream 256 MiB weight bundles and benchmark the same two prompts in Ohio.
- [x] 6.6 Save timing, token IDs, reproducibility limits and cleanup evidence.

## 7. Independent Qwen4 expert compilation
- [x] 7.1 Compile the routed projections to worker-specific 256 MiB bundles without starting inference.
- [x] 7.2 Publish the manifest last and check size, SHA-256, topology, owner and row coverage before readiness.
- [x] 7.3 Time three fresh Fargate groups loading the same bank directly from S3.
- [x] 7.4 Compare TCP on the same host and check generated token IDs, startup and teardown.

## 8. Standalone text graph

- [x] 8.1 Compile the remaining tensors, tokenizer and model configuration to a bank-bound image.
- [x] 8.2 Exclude the source format reader from the graph binary and test malformed images.
- [x] 8.3 Transfer the planner's sockets to a graph worker and validate the handoff.
- [x] 8.4 Run isolated inference and compare the emitted IDs, prefill, decode and memory against the GGUF control in Ohio.

## 9. Rust layer graph and distributed execution

- [x] 9.1 Compile typed layer operations, residual edges and part masks from the BMLX index.
- [x] 9.2 Publish a versioned program and fragment inventory, and reject malformed downloads.
- [x] 9.3 Implement direct graph-stage communication and expert socket ownership transfer.
- [x] 9.4 Verify parity of one-stage and split execution, benchmark both wait policies and report AWS resource use.
- [x] 9.5 Select greedy tokens on the final stage and verify ID-only return payloads with synthetic CPU graphs.
- [x] 9.6 Rerun the paired model in Ohio with protocol 2 and compare IDs and throughput against the [control](ids/README.md).
