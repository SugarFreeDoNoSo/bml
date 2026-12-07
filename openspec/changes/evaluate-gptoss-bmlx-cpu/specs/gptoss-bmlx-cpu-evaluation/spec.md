## ADDED Requirements

### Requirement: Comparable CPU sublayer runs
The pilot SHALL run the two pinned post-attention inputs in both BMLX layouts on one AWS CPU worker and check ordered routing and numerical output before accepting timings.

#### Scenario: Complete comparison
- **WHEN** both inputs pass the independent FP32 check and each layout reproduces its verified output
- **THEN** report per-layout latency, peak RSS, bytes, reads, region and compute configuration separately from model throughput.

### Requirement: Full model throughput
The CPU engine SHALL process all 24 layers from token IDs to logits with BMLX expert projections and retain causal KV state across generated positions.

#### Scenario: Report tokens per second
- **WHEN** reference logits and greedy tokens pass the predeclared numerical check for two consecutive positions
- **THEN** report prompt and actual generated token counts, separate prefill and decode times, warmups and raw timed samples.
