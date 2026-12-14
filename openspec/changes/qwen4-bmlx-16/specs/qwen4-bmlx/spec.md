## ADDED Requirements

### Requirement: Remote expert evaluation
The Qwen4 adapter SHALL preserve all 40 layers and dispatch all eight routed experts per token per layer to 16 resident workers without fallback.

#### Scenario: Successful dispatch
- **WHEN** all 10,240 experts have complete quantized gate, up and down projections
- **THEN** each worker shall own 640 experts and each response shall match the selected expert and request sequence.

#### Scenario: Bad worker data
- **WHEN** row coverage, type, reply identity or finiteness checks fail
- **THEN** the run shall fail before its measurements are accepted.

### Requirement: Validated decode timing
The benchmark SHALL compare local and distributed greedy output and measure actual decode independently from prefill.

#### Scenario: Publish throughput
- **WHEN** all nine warm-up positions match reference IDs and logits within tolerance
- **THEN** publish three eight-step samples, tokens, prefill time, wall time for decode and participation per worker, with aggregate tokens divided by aggregate seconds.
