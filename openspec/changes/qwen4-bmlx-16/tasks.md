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
