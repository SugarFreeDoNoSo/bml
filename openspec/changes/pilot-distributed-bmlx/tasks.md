## 1. Local transport
- [x] 1.1 Read paired Safetensors ranges, preserve complete groups, emit bounded indexed blocks.
- [x] 1.2 Test the CLI with a deterministic fixture and malformed input; attempt an official pinned 20b slice.

## 2. Execution and evidence
- [x] 2.1 Implement local stage runner, test duplicate/conflict/missing/out-of-order results and reduction modes.
- [x] 2.2 Verify real 20b routing and layer output against independent reference; gate 120b.
- [ ] 2.3 Instrument batch and token latency, memory, bytes and correctness. Local projection stages report measured batch barriers, header/payload bytes and process peak RSS; full-token execution and timing remain pending.
- [ ] 2.4 Implement budget reservation, run bounds and verified teardown before any separately authorized small AWS run; compare direct-assignment containers. The Lambda microprobe reserves itemized upper bounds atomically, claims each hold once, binds the original stack and retains the full estimate until verified cleanup and final operator-attributed USD charges. Local tests cover residual inventory, partial bills, overruns and concurrent settlement retries. The local batched vs directly assigned resident container comparison passed the independent 17-row oracle for both modes (see `container-projection-results.json` and `resultados-cpu-gpu.md`). Live teardown and billing evidence remain pending.
- [x] 2.5 Benchmark a Rust resident projection with one and eight blocks per dispatch and verify both real layer inputs.
- [x] 2.6 Prepare and verify a private synchronous Rust Lambda range microprobe, its offline package, cost envelope and cleanup plan.
- [x] 2.7 Compare batch and contiguous expert reads on both validated layer-0 inputs with resident weights.
- [x] 2.8 Prepare private CPU/L4 phase-one artifacts, offline parity gates, disjoint-route cache protocol, cost and teardown plan.
- [ ] 2.9 Verify regional preflight, run both EC2 hosts, record CUDA parity, synchronized times, transfer controls, cleanup and billing evidence. Preflight (2026-12-07): `GetServiceQuota` in `us-east-2` returned 16 Standard On-Demand vCPUs (`L-1216C47A`) and 0 G/VT On-Demand vCPUs (`L-DB2E81BA`); the GPU phase requires at least 4 free. No instances launched.
