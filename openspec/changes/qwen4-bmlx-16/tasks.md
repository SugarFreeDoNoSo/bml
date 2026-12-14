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
- [ ] 4.5 Isolate the numerical divergence of greedy text between batch sizes with fixed token histories and logits.
