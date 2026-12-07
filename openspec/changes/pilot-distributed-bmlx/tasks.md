## 1. Local transport
- [x] 1.1 Read paired Safetensors ranges, preserve complete groups, emit bounded indexed blocks.
- [x] 1.2 Test the CLI with a deterministic fixture and malformed input; attempt an official pinned 20b slice.

## 2. Execution and evidence
- [x] 2.1 Implement local stage runner, test duplicate/conflict/missing/out-of-order results and reduction modes.
- [x] 2.2 Verify real 20b routing and layer output against independent reference; gate 120b.
- [ ] 2.3 Instrument batch and token latency, memory, bytes and correctness.
- [ ] 2.4 Implement budget reservation, run bounds and verified teardown before any separately authorized small AWS run; compare direct-assignment containers.
- [x] 2.5 Benchmark a Rust resident projection with one and eight blocks per dispatch and verify both real layer inputs.
- [x] 2.6 Prepare and verify a private synchronous Rust Lambda range microprobe, its offline package, cost envelope and cleanup plan.
- [x] 2.7 Compare batch and contiguous expert reads on both validated layer-0 inputs with resident weights.
- [x] 2.8 Prepare private CPU/L4 phase-one artifacts, offline parity gates, disjoint-route cache protocol, cost and teardown plan.
- [ ] 2.9 Verify regional preflight, run both EC2 hosts, record CUDA parity, synchronized times, transfer controls, cleanup and billing evidence.
